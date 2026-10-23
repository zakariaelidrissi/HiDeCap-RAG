import json
import argparse


def count_relevant_clips(input_path):
    with open(input_path, "r") as f:
        data = json.load(f)

    queries = data.get("queries", [])

    total_clips = 0
    for query in queries:
        clips = query.get("relevant_clips", [])
        total_clips += len(clips)

    print(f"Total queries        : {len(queries)}")
    print(f"Total relevant_clips : {total_clips}")
    print(f"Avg clips per query  : {total_clips / len(queries):.2f}" if queries else "No queries found.")

    return total_clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Count relevant_clips in a JSON file.")
    parser.add_argument("input", help="Path to the JSON file")

    args = parser.parse_args()
    count_relevant_clips(args.input)