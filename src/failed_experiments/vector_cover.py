from __future__ import annotations

from curses import meta
import json
import math
import re
from collections import Counter

from base import CompressionExperiment
from metrics import tokenize



class VectorCoverExperiment(CompressionExperiment):
    """
    Uses a greedy vector coverage algorithm to select the most information-dense
    chunks of the document.
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def _find_largest_list(self, data: object, path: list[str | int]) -> tuple[list[str | int] | None, list[object] | None]:
        best_path = None
        best_list = None
        max_len = -1

        if isinstance(data, list):
            # Found a list, check its size
            # We prioritize list length (number of items) as proxy for "compressibility by selection"
            if len(data) > max_len:
                max_len = len(data)
                best_list = data
                best_path = path
            
            # Optionally recurse into list items if they are containers?
            # For typical JSON data, list of objects is the leaf structure we want.
            # We don't want to compress [ [A], [B] ] by selecting from A or B individually.
            # We want to select [A] or [B].
            # So we stop here.
        
        elif isinstance(data, dict):
            for k, v in data.items():
                p, l = self._find_largest_list(v, path + [k])
                if l is not None and len(l) > max_len:
                    max_len = len(l)
                    best_list = l
                    best_path = p
        
        return best_path, best_list

    def _replace_at_path(self, data: object, path: list[str | int], new_val: object) -> object:
        if not path:
            return new_val
        
        key = path[0]
        if isinstance(data, list):
            idx = int(key)
            # Create new list with replaced item
            # Note: This assumes path is valid
            return data[:idx] + [self._replace_at_path(data[idx], path[1:], new_val)] + data[idx+1:]
        elif isinstance(data, dict):
            new_data = data.copy()
            new_data[key] = self._replace_at_path(data[key], path[1:], new_val)
            return new_data
        return data

    def compress(self, text: str) -> str:
        # 1. Generic Chunking
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return text

        # Find the largest list to compress
        target_path, items = self._find_largest_list(data, [])
        
        is_wrapped = True
        if items is None:
            # Fallback: Treat the top level data as a single item in a list?
            # Or try to use dict values?
            is_wrapped = False
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                # If no list found deeper, maybe the dict itself is the collection
                items = list(data.values())
            else:
                return text

        # If we still have effectively 1 item (and it's huge), we can't really select.
        # But if we found the 795 items list, we are good.

        chunks = []
        for i, item in enumerate(items):
            chunk_str = json.dumps(item)
            chunks.append((i, item, chunk_str))

        if not chunks:
            return text

        # 2. Vectorization
        global_tokens = tokenize(text)
        global_vec = Counter(global_tokens)
        
        global_norm_sq = sum(v * v for v in global_vec.values())
        global_norm = math.sqrt(global_norm_sq)

        if global_norm == 0:
            return text

        chunk_vecs = []
        for i, item, chunk_str in chunks:
            vec = Counter(tokenize(chunk_str))
            norm_sq = sum(v * v for v in vec.values())
            chunk_vecs.append({
                "index": i,
                "vec": vec,
                "norm_sq": norm_sq,
                "norm": math.sqrt(norm_sq)
            })

        # 3. Greedy Selection
        residual = global_vec.copy()
        selected_indices = set()
        current_vec: Counter[str] = Counter()
        
        # Using 60% token budget as a heuristic for significant compression
        token_limit = len(global_tokens) * 0.6

        while True:
            best_score = -float("inf")
            best_chunk_idx = -1
            best_chunk_vec_dict = None

            for cv in chunk_vecs:
                if cv["index"] in selected_indices:
                    continue
                
                vec = cv["vec"]
                norm_sq = cv["norm_sq"]
                
                dot_r_v = 0
                for t, count in vec.items():
                    dot_r_v += residual[t] * count
                
                score = 2 * dot_r_v - norm_sq
                
                if score > best_score:
                    best_score = score
                    best_chunk_idx = cv["index"]
                    best_chunk_vec_dict = cv

            if best_chunk_idx == -1 or best_score <= 0:
                break

            selected_indices.add(best_chunk_idx)
            
            best_vec = best_chunk_vec_dict["vec"]
            for t, count in best_vec.items():
                residual[t] -= count
                current_vec[t] += count

            dot_prod = 0
            current_norm_sq = 0
            for t, count in current_vec.items():
                dot_prod += global_vec[t] * count
                current_norm_sq += count * count
            
            current_norm = math.sqrt(current_norm_sq)
            
            if current_norm > 0:
                cosine = dot_prod / (global_norm * current_norm)
                current_tokens_count = sum(current_vec.values())
                
                # Stop condition: high similarity OR token budget exceeded
                if cosine > 0.95 or current_tokens_count > token_limit:
                    break

        # 4. Reconstruction
        selected_sorted = sorted(list(selected_indices))
        result_list = [items[i] for i in selected_sorted]
        
        if is_wrapped and target_path is not None:
            # Reconstruct the full object
            final_data = self._replace_at_path(data, target_path, result_list)
            return json.dumps(final_data)
        else:
            # Just return the list
            return json.dumps(result_list)
