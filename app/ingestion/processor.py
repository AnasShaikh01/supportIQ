import re
import hashlib
from typing import List, Dict, Any
from transformers import AutoTokenizer
from app.core.config import settings

tokenizer = AutoTokenizer.from_pretrained(settings.EMBEDDING_MODEL_NAME)

def clean_text(text: str) -> str:
    # Use standard string replace for exact CRLF matches to avoid regex escaping issues
    text = text.replace('\r\n', '\n')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))

def process_extracted_document(doc_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    filename = doc_data["filename"]
    file_hash = doc_data["file_hash"]
    file_ext = doc_data["file_ext"]
    
    processed_chunks: List[Dict[str, Any]] = []
    global_chunk_index = 0
    current_heading_path = []
    
    def emit_chunk(text_chunk: str):
        nonlocal global_chunk_index
        text_chunk = text_chunk.strip()
        if not text_chunk or not re.search(r'[a-zA-Z0-9]', text_chunk):
            return
            
        chunk_hash = hashlib.sha256(text_chunk.encode('utf-8')).hexdigest()
        chunk_id = f"{file_hash}_{global_chunk_index}"
        
        processed_chunks.append({
            "chunk_id": chunk_id,
            "text": text_chunk,
            "metadata": {
                "file_hash": file_hash,
                "filename": filename,
                "file_ext": file_ext,
                "page_number": page_num,
                "chunk_index": global_chunk_index,
                "heading_path": list(current_heading_path),
                "char_count": len(text_chunk),
                "word_count": len(text_chunk.split()),
                "token_count": count_tokens(text_chunk),
                "chunk_hash": chunk_hash
            }
        })
        global_chunk_index += 1

    def get_overlap(text_chunk: str) -> str:
        if settings.CHUNK_OVERLAP <= 0:
            return ""
        tokens = tokenizer.encode(text_chunk, add_special_tokens=False)
        overlap_text = tokenizer.decode(tokens[-settings.CHUNK_OVERLAP:]).lstrip()
        
        space_idx = overlap_text.find(" ")
        return overlap_text[space_idx+1:] if space_idx != -1 else overlap_text

    for page_info in doc_data["pages"]:
        page_num = page_info["page_number"]
        cleaned_page = clean_text(page_info["text"])
        paragraphs = cleaned_page.split("\n\n")
        current_chunk_text = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para: continue
            
            # Corrected Markdown heading regex
            if file_ext == "md" and para.startswith("#"):
                match = re.match(r'^(#{1,6})\s+(.+)$', para)
                if match:
                    level = len(match.group(1))
                    title = match.group(2).strip()
                    current_heading_path = current_heading_path[:level-1] + [title]
            
            # 1. Try appending the whole paragraph
            combined_para = current_chunk_text + ("\n\n" + para if current_chunk_text else para)
            if count_tokens(combined_para) <= settings.CHUNK_SIZE:
                current_chunk_text = combined_para
                continue
                
            # 2. Exceeds size: emit current chunk and apply overlap
            if current_chunk_text:
                emit_chunk(current_chunk_text)
                current_chunk_text = get_overlap(current_chunk_text)
                
            # 3. Try appending again to the new overlapping base
            combined_para = current_chunk_text + ("\n\n" + para if current_chunk_text else para)
            if count_tokens(combined_para) <= settings.CHUNK_SIZE:
                current_chunk_text = combined_para
            else:
                # 4. Paragraph is still too large, split by sentences
                sentences = re.split(r'(?<=[.?!])\s+', para)
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence: continue
                    
                    combined_sent = current_chunk_text + (" " + sentence if current_chunk_text else sentence)
                    if count_tokens(combined_sent) <= settings.CHUNK_SIZE:
                        current_chunk_text = combined_sent
                    else:
                        if current_chunk_text:
                            emit_chunk(current_chunk_text)
                            current_chunk_text = get_overlap(current_chunk_text)
                        
                        combined_sent = current_chunk_text + (" " + sentence if current_chunk_text else sentence)
                        if count_tokens(combined_sent) <= settings.CHUNK_SIZE:
                            current_chunk_text = combined_sent
                        else:
                            # 5. Token-level fallback for massive strings
                            all_tokens = tokenizer.encode(combined_sent, add_special_tokens=False)
                            step = settings.CHUNK_SIZE - settings.CHUNK_OVERLAP
                            for i in range(0, len(all_tokens), step):
                                chunk_slice = all_tokens[i : i + settings.CHUNK_SIZE]
                                # If it's the last slice, hold it in current_chunk_text
                                if i + step >= len(all_tokens):
                                    current_chunk_text = tokenizer.decode(chunk_slice)
                                    break
                                emit_chunk(tokenizer.decode(chunk_slice))
                                
        if current_chunk_text.strip():
            emit_chunk(current_chunk_text)
            
    return processed_chunks