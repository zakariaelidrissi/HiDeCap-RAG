from inference.videoRAG import VideoRAG, InteractivePipeline

def main():
    # Initialize in build mode
    pipeline = VideoRAG(
        build_mode=True,
        device="cuda"
    )

    # List your videos
    video_paths = [
        "videos/video1.mp4",
        "videos/video2.mp4",
        "videos/video3.mp4"
    ]

    video_ids = [
        "video_001",
        "video_002",
        "video_003"
    ]

    # Build the complete index
    pipeline.build_index_from_videos(
        video_paths=video_paths,
        video_ids=video_ids,
        save_path="./my_video_index"
    )

    print("\n[OK] Index built and saved!")
    print("  You can now use it for search")

    ############ Simple search (text) ############

    # Load the existing index
    pipeline = VideoRAG(
        index_path="./my_video_index",
        device="cuda"
    )

    # Search
    results = pipeline.search(
        query_text="A cat playing with a red ball",
        top_k=10,
        enable_reranking=True,
        enable_temporal_coherence=True
    )

    # Display the results
    print("\n" + "="*80)
    print("Search Results")
    print("="*80 + "\n")

    for i, result in enumerate(results[:5], 1):
        print(f"{i}. Video: {result['video_id']}")
        print(f"   Segment: {result['segment_id']}")
        print(f"   Time: [{result['t_start']:.1f}s - {result['t_end']:.1f}s]")
        print(f"   Score: {result['overall_score']:.4f}")
        print(f"   Caption: {result['captions'][0] if result['captions'] else 'N/A'}")
        print()
    
    pipeline.export_results(results, "search_results.json", format="json")

    """
    ############  Multimodal Search ############

    # Search with text + image
    results = pipeline.search(
        query_text="Cat playing",
        query_image_path="reference_cat.jpg",
        top_k=10,
        enable_reranking=True
    )

    print(f"\n[OK] Found {len(results)} Multimodal results")

    ############ Search with Filters ############

    # Constrained search
    results = pipeline.search(
        query_text="Person running",
        top_k=5,
        min_duration=3.0,
        max_duration=10.0,
        video_ids=["vid1", "vid2"],
        enable_reranking=True,
        enable_temporal_coherence=True
    )

    print(f"\n[OK] {len(results)} Filtered results")

    ############ Batch search ############

    # Multiple queries at once
    queries = [
        {"text": "Cat playing"},
        {"text": "Person running"},
        {"text": "Sunset"}
    ]

    all_results = pipeline.batch_search(
        queries=queries,
        top_k=5,
        output_path="batch_results.json"
    )

    print(f"\n[OK] {len(all_results)} requests processed")

    """

if __name__ == "__main__":

    # main()

    InteractivePipeline().run()