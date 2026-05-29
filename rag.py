import numpy as np
import difflib
from typing import List, Dict, Any, Tuple
from router import GeminiRouter

def calculate_fuzzy_score(query: str, col: Dict[str, Any]) -> float:
    """
    Computes a typo-tolerant fuzzy match score (0.0 to 1.0) between user query terms 
    and column metadata (name, business title, description, type) using difflib.
    """
    query_lower = query.lower().strip()
    col_name = str(col.get('column_name', '')).lower()
    bus_title = str(col.get('business_title', '')).lower()
    col_desc = str(col.get('description', '')).lower()
    col_type = str(col.get('logical_type', '')).lower()
    
    # 1. Calculate sequence matcher ratios for exact matches
    r_name = difflib.SequenceMatcher(None, query_lower, col_name).ratio()
    r_title = difflib.SequenceMatcher(None, query_lower, bus_title).ratio()
    
    max_ratio = max(r_name, r_title)
    
    # 2. Substring boost
    if query_lower in col_name:
        max_ratio = max(max_ratio, 0.95)
    elif query_lower in bus_title:
        max_ratio = max(max_ratio, 0.90)
    elif query_lower in col_desc:
        max_ratio = max(max_ratio, 0.60)
        
    # 3. Token-level matching for multiple words
    words = [w for w in query_lower.split() if len(w) > 2]
    for w in words:
        if w in col_name:
            max_ratio = max(max_ratio, 0.85)
        elif w in bus_title:
            max_ratio = max(max_ratio, 0.80)
        else:
            # Typo matching on tokens (e.g. "spnd" -> "monthly_spend")
            m_name = difflib.SequenceMatcher(None, w, col_name).ratio()
            m_title = difflib.SequenceMatcher(None, w, bus_title).ratio()
            if m_name > 0.70 or m_title > 0.70:
                max_ratio = max(max_ratio, max(m_name, m_title) * 0.85)
                
    return max_ratio

class DictionaryRAGIndex:
    def __init__(self, data_dictionary: List[Dict[str, Any]]):
        """
        data_dictionary: List of dicts representing columns enriched by Gemini, each containing:
            - column_name
            - business_title
            - description
            - logical_type
            - is_pii
            - pii_category
            - data_quality_warning
        """
        self.data_dictionary = data_dictionary
        self.embeddings: List[np.ndarray] = []
        self.indexed = False

    def build_index(self, router: GeminiRouter):
        """Generates embeddings for all columns in the dictionary using the router."""
        if not self.data_dictionary:
            self.embeddings = []
            self.indexed = False
            return

        self.embeddings = []
        for col in self.data_dictionary:
            # Construct a rich text representation of the column metadata
            col_text = (
                f"Column: {col.get('column_name', '')} | "
                f"Title: {col.get('business_title', '')} | "
                f"Description: {col.get('description', '')} | "
                f"Logical Type: {col.get('logical_type', '')} | "
                f"PII: {'Yes' if col.get('is_pii') else 'No'} ({col.get('pii_category') or 'N/A'}) | "
                f"Quality Warning: {col.get('data_quality_warning') or 'None'}"
            )
            try:
                vec = router.generate_embedding(col_text)
                self.embeddings.append(np.array(vec, dtype=np.float32))
            except Exception as e:
                # Fallback: Zero vector if API fails
                logger_msg = f"Failed embedding for column '{col.get('column_name')}': {str(e)}"
                router._log_status(logger_msg, is_warning=True)
                self.embeddings.append(np.zeros(768, dtype=np.float32))

        self.indexed = True

    def search(self, query: str, router: GeminiRouter, k: int = 3) -> List[Tuple[Dict[str, Any], float]]:
        """
        Searches the columns in the dictionary using a hybrid score of 
        70% Gemini Cosine Similarity and 30% Typo-Tolerant difflib Fuzzy Match.
        """
        results = []
        
        # Determine if we can use embeddings
        has_embeddings = self.indexed and len(self.embeddings) > 0
        query_vec = None
        
        if has_embeddings:
            try:
                query_vec = np.array(router.generate_embedding(query), dtype=np.float32)
            except Exception as e:
                router._log_status(f"[WARNING] Vector embedding failed for search query: {str(e)}", is_warning=True)
                has_embeddings = False

        for idx, col in enumerate(self.data_dictionary):
            # Calculate fuzzy ratio
            fuzzy_score = calculate_fuzzy_score(query, col)
            
            # Calculate vector cosine similarity
            vector_score = 0.0
            if has_embeddings and query_vec is not None:
                col_vec = self.embeddings[idx]
                dot_val = np.dot(query_vec, col_vec)
                norm_q = np.linalg.norm(query_vec)
                norm_c = np.linalg.norm(col_vec)
                if norm_q > 0 and norm_c > 0:
                    vector_score = float(dot_val / (norm_q * norm_c))
                    
            # Hybrid combined score: 70% vector semantic similarity, 30% fuzzy matching
            combined_score = (0.7 * vector_score) + (0.3 * fuzzy_score)
            
            # If we don't have embeddings, fallback 100% to fuzzy search score
            if not has_embeddings:
                combined_score = fuzzy_score
                
            results.append((col, combined_score))
            
        # Sort by score descending
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]

    def ask_agent(self, query: str, chat_history: List[Dict[str, str]], router: GeminiRouter) -> Tuple[str, List[Dict[str, Any]]]:
        """
        RAG search for schema metadata (RAG) and queries Gemini with conversational context.
        Note: This is the Schema catalog agent responder.
        """
        matches = self.search(query, router, k=5)
        matched_cols = [item[0] for item in matches]
        
        context_str = ""
        for idx, col in enumerate(matched_cols):
            context_str += (
                f"{idx+1}. Column: `{col.get('column_name')}`\n"
                f"   - Business Title: {col.get('business_title')}\n"
                f"   - Description: {col.get('description')}\n"
                f"   - Logical Type: {col.get('logical_type')}\n"
                f"   - PII: {'YES' if col.get('is_pii') else 'No'} (Category: {col.get('pii_category') or 'N/A'})\n"
                f"   - Quality Warnings: {col.get('data_quality_warning') or 'None'}\n\n"
            )
            
        history_str = ""
        for turn in chat_history[-6:]:
            role = "User" if turn['role'] == 'user' else "Assistant"
            history_str += f"{role}: {turn['content']}\n"
            
        system_instruction = (
            "You are Lexi, the intelligent AI Data Dictionary Chat Agent for LexiData AI.\n"
            "Your job is to answer questions about the active dataset's schema and structure.\n"
            "Use the provided context of highly relevant column definitions to give accurate, detailed, and professional responses.\n"
            "Guidelines:\n"
            "- Be direct, helpful, and concise.\n"
            "- Refer to columns by their exact `column_name` in backticks, e.g. `user_id`.\n"
            "- If a column has high fuzzy relevance to the user's typos, address it cleanly."
        )
        
        prompt = (
            f"=== DATA DICTIONARY RELEVANT COLUMNS ===\n"
            f"{context_str or 'No relevant columns found.'}\n"
            f"=== CONVERSATION HISTORY ===\n"
            f"{history_str}\n"
            f"User Question: {query}\n"
            f"Provide your answer below:"
        )
        
        response_text = router.generate_content(
            prompt=prompt,
            system_instruction=system_instruction
        )
        
        return response_text, matched_cols
