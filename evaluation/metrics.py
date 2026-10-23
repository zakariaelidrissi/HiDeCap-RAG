from typing import List, Set



# ============================================================================
# METRICS IMPLEMENTATION
# ============================================================================

class Metrics:
    """Collection of evaluation metrics"""
    
    @staticmethod
    def recall_at_k(predictions: List[str], ground_truth: Set[str], k: int) -> float:
        """Calculate Recall@K"""
        if not ground_truth:
            return 0.0
        top_k = set(predictions[:k])
        relevant_retrieved = len(top_k & set(ground_truth))
        return relevant_retrieved / len(ground_truth)
    
    @staticmethod
    def average_precision(predictions: List[str], ground_truth: Set[str]) -> float:
        """Calculate Average Precision"""
        if not ground_truth:
            return 0.0
        
        score = 0.0
        num_hits = 0.0
        
        for i, pred in enumerate(predictions):
            if pred in ground_truth:
                num_hits += 1.0
                score += num_hits / (i + 1.0)
        
        return score / len(ground_truth)
    
    @staticmethod
    def reciprocal_rank(predictions: List[str], ground_truth: Set[str]) -> float:
        """Calculate Reciprocal Rank"""
        for i, pred in enumerate(predictions):
            if pred in ground_truth:
                return 1.0 / (i + 1.0)
        return 0.0
    
    @staticmethod
    def temporal_iou(pred_start: float, pred_end: float, 
                     gt_start: float, gt_end: float) -> float:
        """Calculate Temporal IoU"""
        intersection_start = max(pred_start, gt_start)
        intersection_end = min(pred_end, gt_end)
        intersection = max(0, intersection_end - intersection_start)
        
        union = (pred_end - pred_start) + (gt_end - gt_start) - intersection
        
        return intersection / union if union > 0 else 0.0