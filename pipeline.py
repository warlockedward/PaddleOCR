#!/usr/bin/env python3
"""
PaddleOCR-VL FastGPT API Bridge
Based on MinerU FastGPT integration pattern
"""
import os
import sys
import logging
import tempfile
import argparse
import base64
import asyncio
import traceback
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from glob import glob
import re
import html

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("pipeline")

# Paddle monkeypatch (required)
try:
    import paddle
    def patch_paddle():
        if hasattr(paddle, 'base') and hasattr(paddle.base, 'libpaddle'):
            if hasattr(paddle.base.libpaddle, 'AnalysisConfig'):
                if not hasattr(paddle.base.libpaddle.AnalysisConfig, 'set_optimization_level'):
                    paddle.base.libpaddle.AnalysisConfig.set_optimization_level = lambda self, x: None
                    logger.info("Patched Paddle AnalysisConfig")
    patch_paddle()
except ImportError:
    logger.critical("Paddle not found")
    sys.exit(1)

# PyMuPDF for PDF validation (optional)
try:
    import fitz
except ImportError:
    fitz = None
    logger.warning("PyMuPDF not found - PDF page count unavailable")

# Import PaddleOCR-VL
from paddleocr._pipelines.paddleocr_vl import PaddleOCRVL

# FastAPI app
app = FastAPI(title="PaddleOCR-VLM FastGPT Bridge")

# Global variables
paddle_vlm = None
pool = ThreadPoolExecutor(max_workers=1)

# Helper: Convert images to base64
def img_to_base64(img_path: str) -> str:
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def embed_images_as_base64(md_content: str, image_dir: str) -> str:
    """Embed local images as base64 data URIs - Handles both Markdown and HTML img tags"""
    if not md_content or not os.path.exists(image_dir):
        return md_content
    
    import re
    
    # 1. Handle standard Markdown images: ![alt](path)
    def replace_markdown_img(match):
        try:
            img_rel_path = match.group(1)
            img_name = os.path.basename(img_rel_path)
            img_path = os.path.join(image_dir, img_name)
            
            if os.path.exists(img_path):
                img_base64 = img_to_base64(img_path)
                logger.debug(f"Embedded markdown image: {img_name}")
                return f"![](data:image/png;base64,{img_base64})"
            else:
                logger.warning(f"Image not found: {img_path}")
                return match.group(0)
        except Exception as e:
            logger.error(f"Error processing markdown image: {e}")
            return match.group(0)

    md_content = re.sub(r'!\[.*?\]\((.*?)\)', replace_markdown_img, md_content)

    # 2. Handle HTML images: <img src="path" ... /> or <div ...><img src="path" ... /></div>
    # Pattern matches src="..." inside an img tag, optionally wrapped in div
    def replace_html_img(match):
        try:
            # Extract src value
            src_match = re.search(r'src=["\'](.*?)["\']', match.group(0))
            if not src_match:
                return match.group(0)
                
            img_rel_path = src_match.group(1)
            img_name = os.path.basename(img_rel_path)
            img_path = os.path.join(image_dir, img_name)
            
            # Try multiple possible paths for the image
            possible_paths = [
                os.path.join(image_dir, img_name),                 # standard: output/images/name.jpg
                os.path.join(os.path.dirname(image_dir), img_name), # parent: output/name.jpg
                os.path.join(os.path.dirname(image_dir), img_rel_path), # relative: output/imgs/name.jpg
            ]
            
            found_path = None
            for p in possible_paths:
                if os.path.exists(p):
                    found_path = p
                    break
            
            if found_path:
                img_base64 = img_to_base64(found_path)
                logger.debug(f"Embedded HTML image: {img_name}")
                # Replace the entire matched tag (div or img) with markdown image
                return f"![](data:image/png;base64,{img_base64})"
            else:
                logger.warning(f"HTML Image not found. Tried: {possible_paths}")
                return match.group(0)
        except Exception as e:
            logger.error(f"Error processing HTML image: {e}")
            return match.group(0)

    # Match <div...><img...></div> OR <img...>
    # This regex is a bit broad but should catch the PaddleOCR output format
    # Improved pattern to handle newlines and attributes better
    html_img_pattern = r'(<div[^>]*>\s*<img[^>]+>\s*</div>|<img[^>]+>)'
    
    md_content = re.sub(html_img_pattern, replace_html_img, md_content, flags=re.IGNORECASE | re.DOTALL)
    
    return md_content

def clean_vlm_output(text: str) -> str:
    """Fix common VLM output artifacts, especially malformed HTML tables"""
    if not text:
        return text
        
    import re
    import html
    
    # Debug: Save full raw table HTML to file for inspection
    if "<table>" in text or "<table " in text:
        try:
            import tempfile
            start = text.find("<table")
            end = text.find("</table>", start)
            if end > start:
                table_html = text[start:end+8]  # Include </table>
                debug_file = tempfile.NamedTemporaryFile(mode='w', suffix='_raw_table.html', delete=False, encoding='utf-8')
                debug_file.write(table_html)
                debug_file.close()
                logger.info(f"Raw table saved to: {debug_file.name}")
                logger.info(f"Raw table rows count: {table_html.count('<tr>')}")
        except Exception as e:
            logger.warning(f"Failed to save debug table: {e}")

    # 0. Unescape HTML entities if they are wrongly used for tags
    # e.g. &lt;table&gt; -> <table>
    if "&lt;" in text and "&gt;" in text:
        text = html.unescape(text)

    # 1. Fix malformed attributes FIRST (before other processing)
    # Handle various malformed colspan/rowspan patterns
    
    # Pattern 1: < tdcolspan = "8" > -> <td colspan="8">
    text = re.sub(r'<\s*tdcolspan\s*=\s*(["\']?)(\d+)\1', r'<td colspan="\2"', text, flags=re.IGNORECASE)
    text = re.sub(r'<\s*tdrowspan\s*=\s*(["\']?)(\d+)\1', r'<td rowspan="\2"', text, flags=re.IGNORECASE)
    text = re.sub(r'<\s*thcolspan\s*=\s*(["\']?)(\d+)\1', r'<th colspan="\2"', text, flags=re.IGNORECASE)
    text = re.sub(r'<\s*throwspan\s*=\s*(["\']?)(\d+)\1', r'<th rowspan="\2"', text, flags=re.IGNORECASE)
    
    # Pattern 2: <td colspan = "4" > -> <td colspan="4">
    text = re.sub(r'colspan\s*=\s*(["\']?)(\d+)\1', r'colspan="\2"', text, flags=re.IGNORECASE)
    text = re.sub(r'rowspan\s*=\s*(["\']?)(\d+)\1', r'rowspan="\2"', text, flags=re.IGNORECASE)
    
    # 2. Fix spaced closing tags: < /td > -> </td>
    text = re.sub(r'<\s*/\s*([a-zA-Z0-9]+)\s*>', r'</\1>', text)
    
    # 3. Fix spaced opening tags: < tr > -> <tr>  (but preserve attributes)
    text = re.sub(r'<\s*([a-zA-Z0-9]+)(\s+[^>]*)?\s*>', lambda m: f'<{m.group(1)}{m.group(2) if m.group(2) else ""}>', text)
    
    # 4. Ensure proper spacing in style attributes
    # style='text-align: center;' should stay as-is
    text = re.sub(r'style\s*=\s*(["\'])', r'style=\1', text, flags=re.IGNORECASE)
    
    # 5. Ensure table structural tags are properly formatted
    # Fix common issues with table borders and styles
    text = re.sub(r'<table\s+border\s*=\s*(\d+)', r'<table border=\1', text, flags=re.IGNORECASE)
    
    # 6. Ensure proper line breaks for table structure (helps with debugging and rendering)
    text = text.replace('</tr><tr>', '</tr>\n<tr>')
    text = re.sub(r'<table([^>]*)>', r'\n<table\1>\n', text, flags=re.IGNORECASE)
    text = text.replace('</table>', '\n</table>\n')
    
    # 7. Fix table structure: ensure all rows are properly within table tags
    def fix_table_structure(match):
        """Ensure table has proper structure and all rows are accounted for"""
        table_html = match.group(0)
        
        # Extract table opening tag with attributes
        table_tag_match = re.search(r'<table[^>]*>', table_html, re.IGNORECASE)
        if not table_tag_match:
            return table_html
        
        table_opening = table_tag_match.group(0)
        
        # Find all rows (including those that might be outside the table due to malformation)
        all_rows = re.findall(r'<tr[^>]*>.*?</tr>', table_html, re.DOTALL | re.IGNORECASE)
        
        if not all_rows:
            return table_html
        
        # Ensure first row is header if it looks like one (has many cells with short text)
        first_row = all_rows[0]
        if '<td' in first_row.lower() and '<th' not in first_row.lower():
            # Check if it looks like a header (e.g., cells have style='text-align: center;')
            if "text-align: center" in first_row or "text-align:center" in first_row:
                # Count cells - if row has many cells with short content, it's likely a header
                cells = re.findall(r'<td[^>]*>(.*?)</td>', first_row, re.DOTALL | re.IGNORECASE)
                avg_length = sum(len(c.strip()) for c in cells) / len(cells) if cells else 0
                if avg_length < 50:  # Short cell content = likely header
                    first_row = re.sub(r'<td([^>]*)>', r'<th\1>', first_row, flags=re.IGNORECASE)
                    first_row = re.sub(r'</td>', r'</th>', first_row, flags=re.IGNORECASE)
                    all_rows[0] = first_row
        
        # Validate and fix each row to ensure it has proper opening/closing tags
        validated_rows = []
        for i, row in enumerate(all_rows):
            # Ensure row starts with <tr and ends with </tr>
            if not re.search(r'<tr[^>]*>', row, re.IGNORECASE):
                logger.warning(f"Row {i} missing opening <tr> tag, skipping")
                continue
            if not re.search(r'</tr>', row, re.IGNORECASE):
                logger.warning(f"Row {i} missing closing </tr> tag, adding it")
                row = row + '</tr>'
            
            # Ensure all <td> and <th> tags are properly closed within the row
            # Count opening and closing tags
            td_open = len(re.findall(r'<td[^>]*>', row, re.IGNORECASE))
            td_close = len(re.findall(r'</td>', row, re.IGNORECASE))
            th_open = len(re.findall(r'<th[^>]*>', row, re.IGNORECASE))
            th_close = len(re.findall(r'</th>', row, re.IGNORECASE))
            
            if td_open != td_close:
                logger.warning(f"Row {i}: <td> mismatch - open:{td_open} close:{td_close}")
                # Try to fix by adding missing closing tags
                missing = td_open - td_close
                if missing > 0:
                    row = row.replace('</tr>', '</td>' * missing + '</tr>')
            if th_open != th_close:
                logger.warning(f"Row {i}: <th> mismatch - open:{th_open} close:{th_close}")
                missing = th_open - th_close
                if missing > 0:
                    row = row.replace('</tr>', '</th>' * missing + '</tr>')
            
            validated_rows.append(row)
        
        # NEW: Column consistency validation and fixing
        # Count columns in each row
        col_counts = []
        for row in validated_rows:
            cell_count = len(re.findall(r'<t[dh][^>]*>', row, re.IGNORECASE))
            col_counts.append(cell_count)
        
        # Calculate standard column count using mode (most common)
        if col_counts:
            from collections import Counter
            standard_cols = Counter(col_counts).most_common(1)[0][0]
            logger.info(f"Table standard column count: {standard_cols}")
            
            # Fix rows that don't match standard column count
            for i, row in enumerate(validated_rows):
                actual_cols = col_counts[i]
                if actual_cols < standard_cols:
                    # Add empty cells to match standard
                    missing = standard_cols - actual_cols
                    logger.warning(f"Row {i}: adding {missing} empty cell(s) to match standard ({actual_cols} -> {standard_cols})")
                    # Insert empty cells before </tr>
                    row = row.replace('</tr>', '<td></td>' * missing + '</tr>')
                    validated_rows[i] = row
                elif actual_cols > standard_cols:
                    # More columns than standard - possibly due to colspan
                    logger.warning(f"Row {i}: has {actual_cols} columns, expected {standard_cols} (may have colspan)")
        
        # Check for orphaned content between table tags that might not be in rows

        # This handles cases where VLM output has text outside <tr> tags
        table_content = re.search(r'<table[^>]*>(.*?)</table>', table_html, re.DOTALL | re.IGNORECASE)
        if table_content:
            content = table_content.group(1)
            # Find any text that's not inside <tr> tags
            # This is a sign of broken table structure
            outside_rows = re.sub(r'<tr[^>]*>.*?</tr>', '', content, flags=re.DOTALL | re.IGNORECASE)
            if outside_rows.strip():
                logger.warning(f"Found orphaned content outside <tr> tags: {outside_rows[:100]}...")
        
        # Rebuild table with proper structure
        rows_html = '\n'.join(validated_rows)
        
        # Ensure table has proper closing
        reconstructed = f"{table_opening}\n{rows_html}\n</table>"
        
        logger.info(f"Reconstructed table with {len(validated_rows)} valid rows (from {len(all_rows)} found)")
        
        return reconstructed
    
    # Apply table structure fix to all tables
    text = re.sub(r'<table[^>]*>.*?</table>', fix_table_structure, text, flags=re.DOTALL | re.IGNORECASE)
    
    # 9. Merge consecutive tables that should be one table
    # VLM sometimes splits tables at category rows, creating multiple <table> blocks
    # We merge them if they appear close together (less than 2 newlines apart)
    def merge_consecutive_tables(text):
        """Merge tables that are likely fragments of the same logical table"""
        # Pattern: </table> followed by optional whitespace and <table>
        pattern = r'(</table>)\s*(<table[^>]*>)'
        
        def should_merge(match):
            # Enhanced: check both spacing AND table structure similarity
            between = text[match.start():match.end()]
            newlines = between.count('\n')
            
            if newlines > 2:
                return match.group(0)  # Too far apart - keep separate
            
            # Extract and compare table structures
            table1_end = match.start()
            table2_start = match.end()
            
            # Find the complete tables
            table1_start = text.rfind('<table', 0, table1_end)
            table2_end = text.find('</table>', table2_start)
            
            if table1_start >= 0 and table2_end > table2_start:
                table1 = text[table1_start:table1_end + 8]  # +8 for </table>
                table2 = text[table2_start:table2_end + 8]
                
                # Compare column counts
                rows1 = re.findall(r'<tr[^>]*>.*?</tr>', table1, re.DOTALL | re.IGNORECASE)
                rows2 = re.findall(r'<tr[^>]*>.*?</tr>', table2, re.DOTALL | re.IGNORECASE)
                
                if rows1 and rows2:
                    # Get column count from first row of each table
                    cols1 = len(re.findall(r'<t[dh][^>]*>', rows1[0], re.IGNORECASE))
                    cols2 = len(re.findall(r'<t[dh][^>]*>', rows2[0], re.IGNORECASE))
                    
                    # Only merge if columns match
                    if cols1 == cols2 and cols1 > 0:
                        logger.info(f"Merging consecutive tables with matching structure ({cols1} columns)")
                        return '\n'  # Merge
                    else:
                        logger.info(f"Tables have different structures ({cols1} vs {cols2} cols) - keeping separate")
            
            return match.group(0)  # Keep separate by default

        
        return re.sub(pattern, should_merge, text, flags=re.IGNORECASE)
    
    text = merge_consecutive_tables(text)
    
    # 10. Wrap orphaned <tr> rows that are outside <table> tags
    # This is the CRITICAL fix for the invoice rendering issue
    def wrap_orphaned_rows(text):
        """Find <tr> rows that are not inside <table> tags and wrap them"""
        # Strategy: Process the text and track whether we're inside a table
        lines = text.split('\n')
        result = []
        in_table = False
        orphaned_rows = []
        last_table_attrs = 'border=1'  # Default attributes
        
        for line in lines:
            # Track table state
            if re.search(r'<table[^>]*>', line, re.IGNORECASE):
                in_table = True
                # Extract table attributes for reuse
                match = re.search(r'<table([^>]*)>', line, re.IGNORECASE)
                if match and match.group(1).strip():
                    last_table_attrs = match.group(1)
                # If we have orphaned rows, wrap them first
                if orphaned_rows:
                    logger.warning(f"Wrapping {len(orphaned_rows)} orphaned rows before new table")
                    result.append(f'<table{last_table_attrs}>')
                    result.extend(orphaned_rows)
                    result.append('</table>')
                    orphaned_rows = []
                result.append(line)
            elif re.search(r'</table>', line, re.IGNORECASE):
                in_table = False
                result.append(line)
            elif re.search(r'<tr[^>]*>', line, re.IGNORECASE):
                # Found a table row
                if in_table:
                    # Normal case - row is inside a table
                    result.append(line)
                else:
                    # ORPHANED ROW - not inside a table!
                    logger.warning(f"Found orphaned <tr> row: {line[:80]}...")
                    orphaned_rows.append(line)
            else:
                # Regular content
                if orphaned_rows:
                    # We have orphaned rows and hit non-row content
                    # Wrap the orphaned rows and output them
                    logger.info(f"Wrapping {len(orphaned_rows)} orphaned rows")
                    result.append(f'<table{last_table_attrs}>')
                    result.extend(orphaned_rows)
                    result.append('</table>')
                    orphaned_rows = []
                result.append(line)
        
        # Handle any remaining orphaned rows at the end
        if orphaned_rows:
            logger.info(f"Wrapping {len(orphaned_rows)} orphaned rows at end of document")
            result.append(f'<table{last_table_attrs}>')
            result.extend(orphaned_rows)
            result.append('</table>')
        
        return '\n'.join(result)
    
    text = wrap_orphaned_rows(text)
    
    # 11. Normalize HTML tables for Markdown compatibility
    # Expand colspan/rowspan into actual cells so FastGPT can convert to Markdown
    def normalize_table_for_markdown(text):
        """Expand colspan/rowspan into actual cells for Markdown compatibility"""
        from html.parser import HTMLParser
        
        class TableNormalizer(HTMLParser):
            def __init__(self):
                super().__init__()
                self.normalized_tables = []
                self.current_table_html = []
                self.current_row = []
                self.in_table = False
                self.in_row = False
                self.in_cell = False
                self.current_cell_content = []
                self.current_cell_tag = None
                self.current_colspan = 1
                self.current_rowspan = 1
                self.table_attrs = ''
                
            def handle_starttag(self, tag, attrs):
                if tag == 'table':
                    self.in_table = True
                    self.current_table_html = []
                    # Preserve table attributes
                    self.table_attrs = ' '.join([f'{k}="{v}"' if v else k for k, v in attrs])
                elif tag == 'tr' and self.in_table:
                    self.in_row = True
                    self.current_row = []
                elif tag in ['td', 'th'] and self.in_row:
                    self.in_cell = True
                    self.current_cell_tag = tag
                    self.current_cell_content = []
                    self.current_colspan = 1
                    self.current_rowspan = 1
                    
                    # Extract colspan/rowspan
                    cell_attrs = []
                    for attr, value in attrs:
                        if attr == 'colspan':
                            try:
                                self.current_colspan = int(value)
                            except:
                                pass
                        elif attr == 'rowspan':
                            try:
                                self.current_rowspan = int(value)
                            except:
                                pass
                        else:
                            # Preserve other attributes like style
                            cell_attrs.append((attr, value))
                    self.cell_attrs = cell_attrs
                    
            def handle_endtag(self, tag):
                if tag == 'table' and self.in_table:
                    self.in_table = False
                    # Build normalized table
                    if self.current_table_html:
                        table_html = f'<table {self.table_attrs}>\n' + '\n'.join(self.current_table_html) + '\n</table>'
                        self.normalized_tables.append(table_html)
                elif tag == 'tr' and self.in_row:
                    self.in_row = False
                    # Build row HTML
                    if self.current_row:
                        row_html = '<tr>' + ''.join(self.current_row) + '</tr>'
                        self.current_table_html.append(row_html)
                elif tag in ['td', 'th'] and self.in_cell:
                    self.in_cell = False
                    content = ''.join(self.current_cell_content)
                    
                    # Build cell attributes string
                    attrs_str = ''
                    if self.cell_attrs:
                        attrs_str = ' ' + ' '.join([f'{k}="{v}"' if v else k for k, v in self.cell_attrs])
                    
                    # Expand colspan by repeating the cell
                    for i in range(self.current_colspan):
                        if i == 0:
                            # First cell has content
                            self.current_row.append(f'<{self.current_cell_tag}{attrs_str}>{content}</{self.current_cell_tag}>')
                        else:
                            # Subsequent cells are empty (colspan expansion)
                            self.current_row.append(f'<{self.current_cell_tag}{attrs_str}></{self.current_cell_tag}>')
                    
                    # Note: rowspan is harder to handle correctly and would require
                    # tracking state across rows. For now, we just expand colspan.
                    # Most invoice tables use colspan more than rowspan.
                    
            def handle_data(self, data):
                if self.in_cell:
                    self.current_cell_content.append(data)
        
        # Parse and normalize
        try:
            parser = TableNormalizer()
            parser.feed(text)
            
            if parser.normalized_tables:
                logger.info(f"Normalized {len(parser.normalized_tables)} table(s) for Markdown compatibility")
                # Replace original tables with normalized ones
                for normalized_table in parser.normalized_tables:
                    # Find and replace the first table
                    match = re.search(r'<table[^>]*>.*?</table>', text, re.DOTALL | re.IGNORECASE)
                    if match:
                        text = text[:match.start()] + normalized_table + text[match.end():]
        except Exception as e:
            logger.warning(f"Failed to normalize tables for Markdown: {e}")
            # Keep original text if normalization fails
        
        return text
    
    text = normalize_table_for_markdown(text)
    
    # 12. Remove duplicate tables
    # This fixes the issue where VLM outputs the same table multiple times
    text = remove_duplicate_tables(text)
    
    # 13. Validate table quality and report
    # This helps identify remaining issues that need attention
    tables = re.findall(r'<table[^>]*>.*?</table>', text, re.DOTALL | re.IGNORECASE)
    for i, table in enumerate(tables):
        quality = validate_table_quality(table)
        if not quality["valid"]:
            logger.warning(f"Table {i} quality issue: {quality['reason']}")
        else:
            logger.info(f"Table {i} validated: {quality['rows']}x{quality['cols']} (empty: {quality.get('empty_ratio', 0):.1%})")
    
    # 14. Final cleanup: remove any orphaned table tags or extra whitespace

    text = re.sub(r'\n{3,}', '\n\n', text)  # Max 2 consecutive newlines
    
    # Debug: Save cleaned table to file
    if "<table>" in text or "<table " in text:
        try:
            import tempfile
            start = text.find("<table")
            end = text.find("</table>", start)
            if end > start:
                table_html = text[start:end+8]  # Include </table>
                debug_file = tempfile.NamedTemporaryFile(mode='w', suffix='_cleaned_table.html', delete=False, encoding='utf-8')
                debug_file.write(table_html)
                debug_file.close()
                logger.info(f"Cleaned table saved to: {debug_file.name}")
                logger.info(f"Cleaned table rows count: {table_html.count('<tr>')}")
        except Exception as e:
            logger.warning(f"Failed to save cleaned table: {e}")
    
    return text

def remove_duplicate_tables(text: str) -> str:
    """检测并移除重复的表格"""
    tables = re.findall(r'<table[^>]*>.*?</table>', text, re.DOTALL | re.IGNORECASE)
    
    if len(tables) <= 1:
        return text
    
    # 计算每个表格的特征哈希
    def get_table_signature(table_html):
        """提取表格的文本内容签名(忽略HTML标签和空白)"""
        rows = re.findall(r'<tr[^>]*>(.*?)</tr>', table_html, re.DOTALL | re.IGNORECASE)
        cells_text = []
        for row in rows:
            cells = re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', row, re.DOTALL | re.IGNORECASE)
            # 去除HTML标签和空白,只保留文本内容
            cells_text.extend([re.sub(r'\s+', '', re.sub(r'<[^>]+>', '', c.strip())) for c in cells])
        
        # 创建签名(前50%的单元格内容)
        signature = '|'.join(cells_text[:max(10, len(cells_text)//2)])
        return signature
    
    # 检测重复
    seen_signatures = {}
    duplicates_indices = set()
    
    for i, table in enumerate(tables):
        sig = get_table_signature(table)
        if sig and sig in seen_signatures:
            logger.warning(f"Found duplicate table at index {i}, similar to index {seen_signatures[sig]}")
            duplicates_indices.add(i)
        else:
            seen_signatures[sig] = i
    
    # 移除重复的表格
    if duplicates_indices:
        logger.info(f"Removing {len(duplicates_indices)} duplicate table(s)")
        # 从后向前删除,避免索引变化
        for idx in sorted(duplicates_indices, reverse=True):
            # 使用更安全的替换方式:只替换第一次出现
            table_to_remove = tables[idx]
            # 找到这个表格在text中的位置
            pos = text.find(table_to_remove)
            if pos >= 0:
                text = text[:pos] + text[pos + len(table_to_remove):]
    
    return text

def validate_table_quality(table_html: str) -> dict:
    """验证表格质量,返回质量报告"""
    rows = re.findall(r'<tr[^>]*>(.*?)</tr>', table_html, re.DOTALL | re.IGNORECASE)
    
    if not rows:
        return {"valid": False, "reason": "No rows found"}
    
    # 统计每行的单元格数
    col_counts = []
    empty_cells = 0
    total_cells = 0
    
    for row in rows:
        cells = re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', row, re.DOTALL | re.IGNORECASE)
        col_counts.append(len(cells))
        total_cells += len(cells)
        # 检查空单元格(去除HTML标签后)
        for cell in cells:
            cell_text = re.sub(r'<[^>]+>', '', cell).strip()
            if not cell_text:
                empty_cells += 1
    
    # 检查列数一致性
    if len(set(col_counts)) > 1:
        return {
            "valid": False,
            "reason": f"Inconsistent column counts: {set(col_counts)}",
            "col_counts": col_counts
        }
    
    # 检查空单元格比例
    empty_ratio = empty_cells / total_cells if total_cells > 0 else 0
    if empty_ratio > 0.6:  # 超过60%空单元格认为质量有问题
        return {
            "valid": False,
            "reason": f"Too many empty cells: {empty_ratio:.1%}",
            "empty_ratio": empty_ratio
        }
    
    return {
        "valid": True,
        "rows": len(rows),
        "cols": col_counts[0] if col_counts else 0,
        "empty_ratio": empty_ratio
    }


def convert_html_table_to_markdown(text: str) -> str:
    """Convert HTML tables to Markdown tables for better rendering compatibility"""
    if not text or ("<table" not in text.lower()):
        return text
    
    import re
    from html.parser import HTMLParser
    
    class TableParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.tables = []
            self.current_table = []
            self.current_row = []
            self.current_cell = []
            self.in_table = False
            self.in_row = False
            self.in_cell = False
            self.cell_is_header = False
            
        def handle_starttag(self, tag, attrs):
            if tag == 'table':
                self.in_table = True
                self.current_table = []
            elif tag == 'tr' and self.in_table:
                self.in_row = True
                self.current_row = []
            elif tag in ['td', 'th'] and self.in_row:
                self.in_cell = True
                self.cell_is_header = (tag == 'th')
                self.current_cell = []
                # Handle colspan/rowspan (simplified - just note it)
                for attr, value in attrs:
                    if attr == 'colspan':
                        # Add empty cells for colspan
                        try:
                            colspan = int(value) - 1
                            self.current_cell.append(f"[colspan={value}]")
                        except:
                            pass
                            
        def handle_endtag(self, tag):
            if tag == 'table' and self.in_table:
                self.in_table = False
                if self.current_table:
                    self.tables.append(self.current_table)
            elif tag == 'tr' and self.in_row:
                self.in_row = False
                if self.current_row:
                    self.current_table.append(self.current_row)
            elif tag in ['td', 'th'] and self.in_cell:
                self.in_cell = False
                cell_text = ''.join(self.current_cell).strip()
                self.current_row.append({
                    'text': cell_text,
                    'is_header': self.cell_is_header
                })
                
        def handle_data(self, data):
            if self.in_cell:
                self.current_cell.append(data)
    
    def table_to_markdown(rows):
        """Convert parsed table rows to Markdown"""
        if not rows:
            return ""
        
        md_lines = []
        
        # Determine column count (max cells in any row)
        max_cols = max(len(row) for row in rows) if rows else 0
        if max_cols == 0:
            return ""
        
        # Process first row as header
        header_row = rows[0]
        header_cells = [cell['text'] if cell['text'] else ' ' for cell in header_row]
        # Pad to max columns
        while len(header_cells) < max_cols:
            header_cells.append(' ')
        
        md_lines.append('| ' + ' | '.join(header_cells) + ' |')
        md_lines.append('|' + '---|' * max_cols)
        
        # Process remaining rows as data
        for row in rows[1:]:
            cells = [cell['text'] if cell['text'] else ' ' for cell in row]
            # Pad to max columns
            while len(cells) < max_cols:
                cells.append(' ')
            md_lines.append('| ' + ' | '.join(cells) + ' |')
        
        return '\n'.join(md_lines)
    
    # Try to convert HTML tables to Markdown
    try:
        parser = TableParser()
        parser.feed(text)
        
        if parser.tables:
            logger.info(f"Converting {len(parser.tables)} HTML table(s) to Markdown")
            
            # Replace each HTML table with Markdown
            for table_data in parser.tables:
                md_table = table_to_markdown(table_data)
                if md_table:
                    # Find and replace the first HTML table
                    match = re.search(r'<table[^>]*>.*?</table>', text, re.DOTALL | re.IGNORECASE)
                    if match:
                        text = text[:match.start()] + '\n\n' + md_table + '\n\n' + text[match.end():]
                        logger.info(f"Converted table with {len(table_data)} rows to Markdown")
    except Exception as e:
        logger.warning(f"Failed to convert HTML table to Markdown: {e}")
        # Return original text if conversion fails
        pass
    
    return text

# Initialize PaddleOCR-VL
def init_model(config):
    """Initialize PaddleOCR-VL"""
    global paddle_vlm
    if paddle_vlm is None:
        logger.info("Initializing PaddleOCR-VL...")
        logger.info(f"VLM Server: {config['vl_rec_server_url']}")
        paddle_vlm = PaddleOCRVL(**config)
        logger.info("PaddleOCR-VL initialized successfully")

def build_table_from_blocks(blocks):
    """Reconstruct table from blocks manually"""
    if not blocks:
        return ""
    
    # Sort by Y coordinate (top to bottom)
    # blocks is likely a list of dicts or objects with bbox
    # We need to handle both cases
    try:
        sorted_blocks = sorted(blocks, key=lambda x: x['bbox'][1] if isinstance(x, dict) else x.bbox[1])
        
        rows = []
        current_row = []
        prev_y = None
        
        for block in sorted_blocks:
            # Get Y and Text
            if isinstance(block, dict):
                y = block['bbox'][1]
                text = block.get('text', '')
            else:
                y = block.bbox[1]
                text = getattr(block, 'text', '')
                
            if prev_y is None or abs(y - prev_y) > 10:  # New row threshold
                if current_row:
                    rows.append(current_row)
                current_row = [text]
            else:
                current_row.append(text)
            prev_y = y
            
        if current_row:
            rows.append(current_row)
            
        # Build markdown table
        if not rows:
            return ""
            
        # Find max columns to normalize
        max_cols = max(len(r) for r in rows)
        
        md_lines = []
        # Header
        header = rows[0] + [''] * (max_cols - len(rows[0]))
        md_lines.append("| " + " | ".join(header) + " |")
        md_lines.append("|" + "---|" * max_cols)
        
        # Body
        for row in rows[1:]:
            padded_row = row + [''] * (max_cols - len(row))
            md_lines.append("| " + " | ".join(padded_row) + " |")
            
        return "\n".join(md_lines) + "\n\n"
    except Exception as e:
        logger.error(f"Error building table from blocks: {e}")
        return ""

# Worker function - MinerU pattern
def process_pdf(pdf_path: str, output_dir: str, **kwargs):
    """Process PDF and return results - following MinerU pattern"""
    try:
        file_stem = Path(pdf_path).stem
        
        # Output directory
        output_path = Path(output_dir) / f"{file_stem}_output"
        os.makedirs(output_path, exist_ok=True)
        # Ensure images dir exists for fitz fallback
        image_dir = os.path.join(str(output_path), "images") 
        os.makedirs(image_dir, exist_ok=True)
        
        logger.info(f"Processing: {pdf_path}")
        logger.info(f"Output dir: {output_path}")
        
        # Debug: Extract text with fitz for comparison
        if fitz:
            try:
                with fitz.open(pdf_path) as doc:
                    page_text = ""
                    for page in doc:
                        page_text += page.get_text()
                    logger.info(f"Fitz extracted text preview (first 500 chars):\n{page_text[:500]}")
            except Exception as e:
                logger.warning(f"Fitz text extraction failed: {e}")

        # Call PaddleOCR-VL predict_iter
        results_iter = paddle_vlm.predict_iter(pdf_path, **kwargs)
        results_list = list(results_iter)
        
        logger.info(f"Got {len(results_list)} page(s) from PaddleOCR-VL")
        
        md_content = ""
        
        # Try to use built-in save_to_markdown first
        try:
            save_dir = str(output_path)
            logger.info(f"Saving results to: {save_dir}")
            
            saved_successfully = False
            for i, res in enumerate(results_list):
                # Debug: Inspect result object structure
                logger.info(f"Page {i} Result Type: {type(res)}")
                if hasattr(res, 'blocks'):
                    logger.info(f"Page {i}: Found 'blocks' attribute with {len(res.blocks)} items")
                else:
                    logger.info(f"Page {i}: No 'blocks' attribute. Dir: {dir(res)[:20]}...")
                
                if hasattr(res, 'save_to_markdown'):
                    res.save_to_markdown(save_path=save_dir)
                    saved_successfully = True
                
            if saved_successfully:
                # Read the generated markdown files
                md_files = glob(os.path.join(save_dir, "*.md"))
                if md_files:
                    md_files.sort()
                    parts = []
                    for md_file in md_files:
                        with open(md_file, 'r', encoding='utf-8') as f:
                            parts.append(f.read())
                    md_content = "\n\n---\n\n".join(parts)
                    
                    # IMPORTANT: Disable aggressive post-processing to match official output
                    # Our table cleaning was too aggressive and broke the structure
                    # VLM's raw output is already high quality
                    # md_content = clean_vlm_output(md_content)  # DISABLED
                    
                    logger.info(f"Read {len(parts)} generated markdown files (using raw VLM output)")
            
            # Fallback/Alternative: Manual extraction if markdown is empty or requested
            if not md_content or kwargs.get('use_layout_detection') is False:
                logger.info("Using manual extraction (fallback or layout detection disabled)")
                parts = []
                for res in results_list:
                    # Try to build from blocks if available
                    if hasattr(res, 'blocks'):
                        parts.append(build_table_from_blocks(res.blocks))
                    else:
                        parts.append(str(res))
                md_content = "\n\n".join(parts)
                # IMPORTANT: Keep raw VLM output, disable post-processing
                # md_content = clean_vlm_output(md_content)  # DISABLED
                logger.info("Using manual extraction (raw VLM output, no post-processing)")


        except Exception as e:
            logger.error(f"Content extraction failed: {e}")
            traceback.print_exc()
            md_content = "Error extracting content"
        
        # Check if images were actually saved by PaddleOCR
        # PaddleOCR might save to 'imgs' or 'images' or root
        saved_images = []
        for root, dirs, files in os.walk(str(output_path)):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    saved_images.append(os.path.join(root, file))
        
        logger.info(f"Found {len(saved_images)} saved images in output dir")

        # Fallback: extract images from PDF using fitz if needed (MinerU pattern)
        # Only if we have markdown content that references images, but no images were saved
        if fitz and (len(saved_images) < 2) and ("<img" in md_content or "![" in md_content):
            logger.warning("Insufficient images saved by PaddleOCR, trying fitz extraction")
            try:
                # We need to match the filenames expected by the markdown
                # Extract filenames from markdown
                expected_images = []
                # Find HTML img src
                html_matches = re.findall(r'src=["\'](.*?)["\']', md_content)
                expected_images.extend([os.path.basename(m) for m in html_matches])
                # Find Markdown img path
                md_matches = re.findall(r'!\[.*?\]\((.*?)\)', md_content)
                expected_images.extend([os.path.basename(m) for m in md_matches])
                
                logger.info(f"Markdown expects images: {expected_images[:5]}...")
                
                with fitz.open(pdf_path) as doc:
                    img_counter = 0
                    for page_num, page in enumerate(doc):
                        for img_index, img in enumerate(page.get_images(full=True)):
                            xref = img[0]
                            base = doc.extract_image(xref)
                            
                            # Try to match expected filename if possible, otherwise generic
                            if img_counter < len(expected_images):
                                img_name = expected_images[img_counter]
                            else:
                                img_name = f"page_{page_num}_img_{img_index}.jpg"
                            
                            # Save to where embed_images_as_base64 expects them (image_dir)
                            img_path = os.path.join(image_dir, img_name)
                            with open(img_path, "wb") as f:
                                f.write(base["image"])
                            img_counter += 1
                logger.info(f"Extracted {img_counter} images with fitz to {image_dir}")
            except Exception as e:
                logger.error(f"Fitz extraction failed: {e}")
        
        # Final scan for images to return
        image_paths = []
        for root, dirs, files in os.walk(str(output_path)):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_paths.append(os.path.join(root, file))
        
        logger.info(f"Processing completed: {len(md_content)} chars")
        return {
            "status": "success",
            "text": md_content,
            "output_path": str(output_path),
            "images": image_paths
        }
        
    except Exception as e:
        logger.error(f"Processing error: {e}")
        traceback.print_exc()
        return {
            "status": "error",
            "message": str(e),
            "file": str(pdf_path)
        }

# FastGPT API Endpoint
@app.post("/v2/parse/file")
async def parse_file(
    file: UploadFile = File(...),
    temperature: float = Form(0.001),
    prompt_label: str = Form(None),
    # VLM sampling parameters
    repetition_penalty: float = Form(None),
    top_p: float = Form(None),
    # Resolution control
    min_pixels: int = Form(None),
    max_pixels: int = Form(None),
):
    """FastGPT-compatible file parsing endpoint"""
    s_time = time.time()
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Save uploaded file
        temp_path = Path(temp_dir) / file.filename
        with open(temp_path, "wb") as f:
            f.write(await file.read())
        
        # Validate PDF and get page count
        total_pages = 0
        if fitz and file.filename.lower().endswith('.pdf'):
            try:
                with fitz.open(str(temp_path)) as pdf_document:
                    total_pages = pdf_document.page_count
                logger.info(f"PDF validated: {total_pages} pages")
            except fitz.fitz.FileDataError:
                return JSONResponse(
                    content={"success": False, "message": "", "error": "Invalid PDF file"},
                    status_code=400
                )
            except Exception as e:
                logger.error(f"Error opening PDF: {str(e)}")
                return JSONResponse(
                    content={"success": False, "message": "", "error": f"Internal server error: {str(e)}"},
                    status_code=500
                )
        
        try:
            # Build OCR parameters
            ocr_params = {}
            
            # If no prompt provided, use a default one for structured documents/tables
            # This helps VLM recognize and keep tables intact
            if prompt_label:
                ocr_params['prompt_label'] = prompt_label
            else:
                # Default prompt for structured document/table recognition
                ocr_params['prompt_label'] = 'ocr'  # Use 'ocr' mode for better table structure preservation
                
            if temperature:
                ocr_params['temperature'] = temperature
            
            # VLM sampling parameters
            if repetition_penalty is not None:
                ocr_params['repetition_penalty'] = repetition_penalty
            if top_p is not None:
                ocr_params['top_p'] = top_p
                
            # Resolution control
            if min_pixels is not None:
                ocr_params['min_pixels'] = min_pixels
            if max_pixels is not None:
                ocr_params['max_pixels'] = max_pixels
            
            logger.info(f"OCR Params: {ocr_params}")
            
            # Process file
            from functools import partial
            worker = partial(process_pdf, str(temp_path), str(temp_dir), **ocr_params)
            
            loop = asyncio.get_running_loop()
            results = await loop.run_in_executor(pool, worker)
            
            # Check for errors
            if results.get("status") == "error":
                return JSONResponse(
                    content={
                        "success": False,
                        "message": "",
                        "error": results.get("message")
                    },
                    status_code=500
                )
            
            # Embed images as base64
            image_dir = os.path.join(results["output_path"], "images")
            md_content_with_base64 = embed_images_as_base64(results["text"], image_dir)
            
            elapsed = time.time() - s_time
            logger.info(f"Request completed in {elapsed:.2f}s")
            
            # Return FastGPT format
            return {
                "success": True,
                "message": "",
                "markdown": md_content_with_base64,
                "pages": total_pages
            }
            
        except Exception as e:
            logger.error(f"API error: {str(e)}")
            traceback.print_exc()
            return JSONResponse(
                content={
                    "success": False,
                    "message": "",
                    "error": f"Internal server error: {str(e)}"
                },
                status_code=500
            )

# Main
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PaddleOCR-VLM FastGPT Bridge")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=7434, help="Server port")
    parser.add_argument("--server-url", default="http://localhost:38989/v1",
                       help="VLM server URL")
    args = parser.parse_args()
    
    # Initialize model  
    config = {
        # VLM Server configuration (required)
        "vl_rec_backend": "vllm-server",
        "vl_rec_server_url": args.server_url,
        
        # CRITICAL: Enable layout detection WITH table-friendly settings
        # This prevents VLM from incorrectly splitting tables
        "use_layout_detection": True,
        
        # Format content as structured data (tables)
        "format_block_content": True,
        
        # Table merging settings - use "large" mode to merge table segments
        # This prevents category rows from splitting tables
        #"layout_merge_bboxes_mode": {
        #    0: "large",    # Text regions - merge aggressively
        #    2: "large",    # Table regions - CRITICAL: merge table segments
        #},
        
        # Expand bounding boxes to avoid splitting table rows
        #"layout_unclip_ratio": {
        #    0: (2.0, 2.0),   # Text expansion
        #    2: (2.0, 2.0),   # Table expansion - helps merge split rows
        #},
        
        # Lower threshold to detect more table regions
        #"layout_threshold": {
        #    0: 0.4,  # Text threshold
        #    2: 0.3,  # Table threshold - lower = more permissive
        #},
        
        # Enable NMS to merge overlapping detections
        "layout_nms": True,

        # Document preprocessing options
        "use_doc_orientation_classify": False,  # 提单PDF方向正确,不需要
        "use_doc_unwarping": False,             # 提单PDF质量好,不需要 (改为False)
        "use_chart_recognition": False,         # 提单没有图表,不需要 (改为False)
        
        # NOTE: repetition_penalty and top_p are INFERENCE-TIME parameters
        # They should be passed in the API endpoint, not here
    }
    
    try:
        init_model(config)
    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        traceback.print_exc()
        sys.exit(1)
    
    # Start server
    logger.info(f"Starting FastGPT bridge on {args.host}:{args.port}")
    logger.info(f"VLM backend: {args.server_url}")
    uvicorn.run(app, host=args.host, port=args.port)

