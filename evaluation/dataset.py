from typing import Dict, List, Set
from pathlib import Path
import json

# ============================================================================
# DATASET LOADER
# ============================================================================

class EvaluationDataset:
    """
    Loads and manages evaluation dataset
    
    Expected JSON format:
    {
        "queries": [
            {
                "id": "q1",
                "query_text ": "person walking on beach",
                "image": "optional_reference_image.jpg",
                "relevant_clips": [
                    {
                        "video_id": "video_001",
                        "clip_id": "video_001_clip_045",
                        "t_start": 45.2,
                        "t_end": 48.7,
                        "relevance": 1.0
                    }
                ]
            }
        ]
    }
    """
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.data = self._load_dataset()
    
    def _load_dataset(self) -> Dict:
        """Load dataset from JSON file"""
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def get_queries(self) -> List[Dict]:
        """Get all queries"""
        return self.data.get('queries', [])
    
    def get_ground_truth(self, query_id: str) -> Set[str]:
        """Get ground truth clip IDs for a query"""
        for query in self.data['queries']:
            if query['id'] == query_id:
                return {
                    clip['clip_id'] 
                    for clip in query.get('relevant_clips', [])
                }
        return set()
    
    def get_temporal_annotation(self, query_id: str) -> Dict:
        """Get temporal annotation for a query"""
        for query in self.data['queries']:
            if query['id'] == query_id:
                clips = query.get('relevant_clips', [])
                if clips:
                    return clips[0]  # Return first relevant clip
        return {}

