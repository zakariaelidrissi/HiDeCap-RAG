from huggingface_hub import snapshot_download

#****************************************************
#               all-mpnet-base-v2 Model             *
#****************************************************

snapshot_download(
    repo_id="sentence-transformers/all-mpnet-base-v2",
    local_dir="./Models/SentenceTransformer_MPNet",
    local_dir_use_symlinks=False,
    resume_download=True
)

print("SentenceTransformer downloaded to: Models/SentenceTransformer_MPNet")

#****************************************************
#            clip-vit-large-patch14 Model           *
#****************************************************

# snapshot_download(
#     repo_id="openai/clip-vit-large-patch14",
#     local_dir="./Models/CLIP_ViT_L_14",
#     local_dir_use_symlinks=False
# )

# print("CLIP downloaded")

#****************************************************
#                 whisper-base Model                *
#****************************************************

# snapshot_download(
#     repo_id="openai/whisper-base",
#     local_dir="./Models/Whisper_Base",
#     local_dir_use_symlinks=False
# )

# print("Whisper downloaded")

#****************************************************
#             CrossEncoder_MiniLM Model             *
#****************************************************

# snapshot_download(
#     repo_id="cross-encoder/ms-marco-MiniLM-L-6-v2",
#     local_dir="./Models/CrossEncoder_MiniLM",
#     local_dir_use_symlinks=False
# )

# print("Cross-Encoder downloaded")

#****************************************************
#               cogvlm2_llama3 Model                *
#****************************************************

# model_id = "zai-org/cogvlm2-llama3-caption"
# local_dir = "./Models/cogvlm2_llama3"

# snapshot_download(
#     repo_id=model_id,
#     local_dir=local_dir,
#     local_dir_use_symlinks=False,  # important for portability
#     resume_download=True
# )
# print("Model downloaded to:", local_dir)

#****************************************************
#               ShareCaptioner Model                *
#****************************************************

# model_id = "Lin-Chen/ShareCaptioner-Video"
# local_dir = "./Models/ShareCaptioner_Video"

# snapshot_download(
#     repo_id=model_id,
#     local_dir=local_dir,
#     local_dir_use_symlinks=False,
#     resume_download=True
# )
# print("ShareCaptioner-Video downloaded to:", local_dir)

#****************************************************
#               VIDEO-LLaVA-7B Model                *
#****************************************************

# model_id = "LanguageBind/Video-LLaVA-7B"
# local_dir = "./Models/Video_LLaVA_7B"

# snapshot_download(
#     repo_id=model_id,
#     local_dir=local_dir,
#     local_dir_use_symlinks=False,
#     resume_download=True
# )

# print("Video-LLaVA-7B downloaded to:", local_dir)

#****************************************************
#                LLAVA-NEXT-7B Model                *
#****************************************************

# model_id = "llava-hf/LLaVA-NeXT-Video-7B-hf"
# local_dir = "./Models/LLaVA_NEXT_7B"

# snapshot_download(
#     repo_id=model_id,
#     local_dir=local_dir,
#     local_dir_use_symlinks=False,
#     resume_download=True
# )

# print("LLaVA-NeXT-7B downloaded to:", local_dir)

#****************************************************
#                LLAVA-NEXT-34B Model               *
#****************************************************

# model_id = "llava-hf/llava-next-34b-hf"
# local_dir = "./Models/LLaVA_NEXT_34B"

# snapshot_download(
#     repo_id=model_id,
#     local_dir=local_dir,
#     local_dir_use_symlinks=False,
#     resume_download=True
# )

# print("LLaVA-NeXT-34B downloaded to:", local_dir)

#****************************************************
#                     BLIP-2 Model                  *
#****************************************************

# model_id = "Salesforce/blip2-opt-2.7b"
# local_dir = "./Models/BLIP2"

# snapshot_download(
#     repo_id=model_id,
#     local_dir=local_dir,
#     local_dir_use_symlinks=False
# )

# print("BLIP-2 downloaded to:", local_dir)