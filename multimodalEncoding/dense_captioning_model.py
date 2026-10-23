
import torch
import numpy as np
from typing import Dict, List
from PIL import Image
from dataStructures.data_structures import Caption, Models
from models.load_model import LoadModel

# ============================================================================
# SECTION 1: DENSE CAPTIONING
# ============================================================================

class DenseCaptioningModel:
    """
    Generate captions at multiple levels:
    - Global: description of the entire video
    - Scene: scene-level descriptions
    - Temporal: dense descriptions (every 2–5 seconds)
    """

    
    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        print(f"Loading the captioning model: {Models.LLAVA_NEXT_7B_MODEL} on {self.device}")

        lm = LoadModel()

        self.processor_l, self.model_l = lm.loadModel(model_name=Models.LLAVA_NEXT_7B_MODEL, model_path=Models.LLAVA_NEXT_7B_MODEL_PATH)        
        
        print(f"[OK] Captioning template loaded on {self.device}")

    def caption_video_llava(
        self,
        frames,        
        frame_prompt="Describe the actions and environment in this video",
        caption_token=100,
        summarize_token=200
    ):
        """
        Generate video captions using LLaVA with proper token handling
        
        Args:
            frames: list of numpy RGB frames
            frame_prompt: base prompt for frame captioning
            caption_token: max tokens for frame captions
            summarize_token: max tokens for summary
        
        Returns:
            global_caption: summarized description of the video
        """
        
        images = [Image.fromarray(f) for f in frames]
        frame_captions = []

        # STEP 1: Generate captions for all frames
        for idx, img in enumerate(images):
            frame_prompt_with_token = "<image>\nDescribe the actions and environment in this frame"
            
            inputs = self.processor_l(
                images=img,
                text=frame_prompt_with_token,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                output_ids = self.model_l.generate(
                    **inputs,
                    max_new_tokens=caption_token,
                    do_sample=False
                )

            # Decode and clean the caption
            full_output = self.processor_l.decode(
                output_ids[0],
                skip_special_tokens=True
            )
            
            # Remove the prompt part if it's echoed in the output
            caption = full_output.replace(frame_prompt_with_token, "").strip()
            
            frame_captions.append(caption)
            
            # print(f"Frame {idx+1}/{len(images)} captioned: {caption[:50]}...")
        
        
        # STEP 2: Generate global summary        
        # Combine all frame captions
        combined_text = "\n".join([
            f"Frame {i+1}: {cap}" 
            for i, cap in enumerate(frame_captions)
        ])
        
        # Use middle frame as visual context
        middle_frame = images[len(images) // 2]
        
        summary_prompt = f"<image>\nBased on these frame-by-frame descriptions of a video, provide a single coherent summary:\n\n{combined_text}\n\nSummary:"
        
        inputs = self.processor_l(
            images=middle_frame,
            text=summary_prompt,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            output_ids = self.model_l.generate(
                **inputs,
                max_new_tokens=summarize_token,
                do_sample=False
            )
        
        # Decode the summary
        full_summary = self.processor_l.decode(
            output_ids[0],
            skip_special_tokens=True
        )
        
        # Clean the summary - remove the prompt if echoed
        global_caption = full_summary.replace(summary_prompt, "").strip()
        
        # Additional cleaning: extract only the summary part
        if "Summary:" in global_caption:
            global_caption = global_caption.split("Summary:")[-1].strip()
        
        # print(f"\nGlobal caption generated: {global_caption[:100]}...")
        
        return global_caption
    
    def generate_global_caption(
        self,
        video_hierarchy: Dict,
        num_samples: int = 5,
        prompt_text="<image>\nDescribe in detail: all human actions, body movements, hand gestures, finger positions, facial expressions, and interactions with objects. Also describe the environment and setting.",
        num_frames: int = 2
    ) -> Caption:
        """
        Generate a global caption for the entire video
        
        Args:
            video_hierarchy: Video hierarchy
            num_samples: Number of clips to sample
        
        Returns:
            Global caption
        """

        print("Generation of the global caption...")
        
        # Sample clips uniformly
        clips = video_hierarchy["clips"]
        step = max(1, len(clips) // num_samples)
        sampled_clips = clips[::step][:num_samples]
        
        # Collect representative frames
        all_frames = []
        for clip in sampled_clips:
            if clip.frames:
                all_frames.extend(clip.frames[:num_frames])  # num_frames frames per clip
        
        caption_text = self.caption_video_llava(
            all_frames,
            frame_prompt=prompt_text,
            summarize_token=200
        )
        
        video_id = video_hierarchy["video"][0].video_id
        caption = Caption(
            text=caption_text,
            level="global",
            segment_id=video_id,
            confidence=1.0
        )
        
        print(f"[OK] Global caption: {caption_text}")
        return caption
    
    def generate_scene_captions(
        self,
        video_hierarchy: Dict,
        prompt_text="<image>\nDescribe in detail: all human actions, body movements, hand gestures, finger positions, and physical interactions visible in this scene. Be specific about what each person is doing.",
        num_clips: int = 3,
        num_frames: int = 2
    ) -> List[Caption]:
        """
        Generate a caption for each scene
        
        Args:
            video_hierarchy: Video hierarchy
        
        Returns:
            List of captions (one per scene)
        """
        print("Generating scene-level captions...")

        
        scene_captions = []
        scenes = video_hierarchy["scenes"]
        
        for scene in scenes:
            # Find the clips of this scene
            scene_clips = [
                clip for clip in video_hierarchy["clips"]
                if clip.parent_id == scene.segment_id
            ]
            
            print("\n" + "="*60)
            print(f"Processing scene {scene.segment_id} with {len(scene_clips)} clips")
            print("="*60)

            if not scene_clips:
                continue

            # Take a few frames of the scene
            frames = []
            for clip in scene_clips[:num_clips]:
                if clip.frames and len(clip.frames) > 0:
                    frames.extend(clip.frames[:num_frames])

            if not frames:
                print(f"Warning: no frames available for scene {scene.segment_id}, skipping")
                continue

            caption_text = self.caption_video_llava(
                frames,
                frame_prompt=prompt_text,
                summarize_token=150
            )
            
            caption = Caption(
                text=caption_text,
                level="scene",
                segment_id=scene.segment_id,
                t_start=scene.t_start,
                t_end=scene.t_end,
                confidence=0.9
            )
            
            scene_captions.append(caption)
        
        print(f"[OK] Generated {len(scene_captions)} scene captions")
        return scene_captions
    
    def generate_temporal_captions(
        self,
        video_hierarchy: Dict,
        prompt_text="<image>\nDescribe in detail: every hand gesture, finger movement, body posture, and physical action visible in this clip. Be precise about positions and movements of fingers, hands, arms, and any objects being manipulated."
    ) -> List[Caption]:
        """
        Generate dense temporal captions (one per clip)
        
        Args:
            video_hierarchy: Video hierarchy
        
        Returns:
            List of temporal captions
        """
        print("Generating temporal captions...")

        
        temporal_captions = []
        clips = video_hierarchy["clips"]
        
        for clip in clips:
            if not clip.frames:
                continue
            
            print("\n" + "="*60)
            print(f"Processing clip {clip.segment_id} with {len(clip.frames)} frames")
            print("="*60)

            caption_text = self.caption_video_llava(
                clip.frames,
                frame_prompt=prompt_text,
                summarize_token=150
            )
            
            caption = Caption(
                text=caption_text,
                level="temporal",
                segment_id=clip.segment_id,
                t_start=clip.t_start,
                t_end=clip.t_end,
                confidence=0.85
            )
            
            temporal_captions.append(caption)
        
        print(f"[OK] Generated {len(temporal_captions)} temporal captions")
        return temporal_captions