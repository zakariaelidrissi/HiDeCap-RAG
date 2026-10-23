import cv2
import numpy as np
import librosa
from typing import Dict, List, Optional, Tuple
from dataStructures.data_structures import VideoSegment
from transnetv2_pytorch import TransNetV2
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector


class HierarchicalVideoDecomposer:
    """
    Decompose videos into a hierarchy: Video -> Scenes -> Clips -> Frames

    Scene detection : TransNetV2 (deep learning, most accurate)
                      fallback -> PySceneDetect AdaptiveDetector
                      fallback -> full video as single scene

    Clip splitting  : Motion-based optical flow (splits at natural action boundaries)
                      fallback -> overlapping sliding window (1.5s / 0.5s stride)
    """

    def __init__(
        self,
        frame_sample_rate: int = 3,       # fps extracted per clip
        min_clip_duration: float = 2.0,   # clips shorter than this are merged
        max_clip_duration: float = 4.0,   # force split if clip grows beyond this
        motion_threshold: float = 1.5,    # optical flow magnitude threshold for split
        scene_threshold: float = 27.0,    # ContentDetector threshold (fallback only)
        use_transnetv2: bool = True,      # True = accurate but slow; False = fast (ContentDetector)
    ):
        self.frame_sample_rate = frame_sample_rate
        self.min_clip_duration = min_clip_duration
        self.max_clip_duration = max_clip_duration
        self.motion_threshold = motion_threshold
        self.scene_threshold = scene_threshold
        self.use_transnetv2 = use_transnetv2

        if use_transnetv2:
            self._load_transnetv2()
        else:
            self.transnetv2_model = None
            print("Scene detection: ContentDetector (fast mode)")

    # =========================================================================
    # INITIALISATION
    # =========================================================================

    def _load_transnetv2(self):
        """Try to load TransNetV2; set to None on failure."""
        try:
            self.transnetv2_model = TransNetV2()
            print("TransNetV2 loaded for scene detection")
        except (ImportError, Exception) as e:
            self.transnetv2_model = None
            print(f"TransNetV2 unavailable ({e}) — falling back to ContentDetector")

    # =========================================================================
    # SCENE DETECTION
    # =========================================================================

    def detect_scenes(self, video_path: str) -> List[Tuple[float, float]]:
        """
        Detect scene boundaries.
        Uses TransNetV2 if use_transnetv2=True, otherwise ContentDetector (fast).

        Returns:
            List of (t_start, t_end) in seconds
        """
        if self.transnetv2_model is not None:
            return self._detect_scenes_transnetv2(video_path)
        return self._detect_scenes_pyscenedetect(video_path)

    def _detect_scenes_transnetv2(self, video_path: str) -> List[Tuple[float, float]]:
        print(f"TransNetV2 scene detection: {video_path}")

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        cap.release()

        try:
            _, single_frame_predictions, _ = self.transnetv2_model.predict_video(video_path)
            if hasattr(single_frame_predictions, 'cpu'):
                single_frame_predictions = single_frame_predictions.cpu().numpy()
            scene_list = self.transnetv2_model.predictions_to_scenes(single_frame_predictions)

            scenes = []
            for start_frame, end_frame in scene_list:
                t_start = float(start_frame) / fps
                t_end = min(float(end_frame) / fps, duration)
                if (t_end - t_start) >= 0.5:
                    scenes.append((t_start, t_end))

            print(f"TransNetV2 detected {len(scenes)} scenes")
            return scenes

        except Exception as e:
            print(f"TransNetV2 failed: {e} — falling back to PySceneDetect")
            return self._detect_scenes_pyscenedetect(video_path)

    def _detect_scenes_pyscenedetect(self, video_path: str) -> List[Tuple[float, float]]:
        print(f"PySceneDetect scene detection: {video_path}")
        try:
            video = open_video(video_path)
            scene_manager = SceneManager()
            scene_manager.add_detector(
                ContentDetector(
                    threshold=self.scene_threshold,
                    min_scene_len=15
                )
            )
            scene_manager.detect_scenes(video)
            scene_list = scene_manager.get_scene_list()

            scenes = [
                (scene[0].get_seconds(), scene[1].get_seconds())
                for scene in scene_list
            ]
            print(f"PySceneDetect detected {len(scenes)} scenes")
            return scenes

        except Exception as e:
            print(f"PySceneDetect failed: {e} — using full video as one scene")
            cap = cv2.VideoCapture(video_path)
            duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            return [(0.0, duration)]

    # =========================================================================
    # CLIP SPLITTING
    # =========================================================================

    def extract_clips_by_motion(
        self,
        video_path: str,
        scene_start: float,
        scene_end: float
    ) -> List[Tuple[float, float]]:
        """
        Split a scene into clips at low-motion moments (natural action boundaries).

        Strategy:
          1. Compute per-frame optical flow magnitude across the scene.
          2. Smooth the signal to remove noise.
          3. Split at local minima where motion < motion_threshold
             AND the current clip has reached min_clip_duration.
          4. Force a split when a clip reaches max_clip_duration.
          5. Merge tail clips shorter than 0.5s into the previous clip.

        Falls back to overlapping sliding window on failure.

        Returns:
            List of (t_start, t_end) in seconds
        """
        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_MSEC, scene_start * 1000)

        motion_scores: List[float] = []
        frame_times: List[float] = []
        prev_gray = None

        while True:
            current_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = current_ms / 1000.0
            if t >= scene_end:
                break
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                magnitude = float(np.mean(
                    np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                ))
                motion_scores.append(magnitude)
                frame_times.append(t)

            prev_gray = gray

        cap.release()

        if len(motion_scores) < 3:
            return self._extract_clips_sliding_window(scene_start, scene_end)

        # Smooth with a half-second window to remove per-frame noise
        kernel_size = max(3, int(video_fps / 2))
        kernel = np.ones(kernel_size) / kernel_size
        smoothed = np.convolve(motion_scores, kernel, mode='same')

        clips: List[Tuple[float, float]] = []
        clip_start = scene_start

        for i in range(1, len(frame_times) - 1):
            t = frame_times[i]
            duration_so_far = t - clip_start

            is_local_min = (
                smoothed[i] < smoothed[i - 1] and
                smoothed[i] < smoothed[i + 1] and
                smoothed[i] < self.motion_threshold
            )
            long_enough = duration_so_far >= self.min_clip_duration
            too_long    = duration_so_far >= self.max_clip_duration

            if (is_local_min and long_enough) or too_long:
                clips.append((clip_start, t))
                clip_start = t

        # Handle the final segment
        tail_duration = scene_end - clip_start
        if tail_duration >= 0.5:
            clips.append((clip_start, scene_end))
        elif clips:
            clips[-1] = (clips[-1][0], scene_end)  # merge short tail
        else:
            clips.append((scene_start, scene_end))

        if not clips:
            return self._extract_clips_sliding_window(scene_start, scene_end)

        print(f"Motion-based: {len(clips)} clips"
              f"[{scene_start:.1f}s – {scene_end:.1f}s]")
        return clips

    def _extract_clips_sliding_window(
        self,
        scene_start: float,
        scene_end: float,
    ) -> List[Tuple[float, float]]:
        """Fallback: overlapping sliding window using min/max clip duration."""
        clip_duration = self.min_clip_duration
        overlap = clip_duration * 0.25
        clips = []
        stride = clip_duration - overlap
        t = scene_start
        while t < scene_end:
            clip_end = min(t + clip_duration, scene_end)
            if (clip_end - t) >= 0.5:
                clips.append((t, clip_end))
            t += stride
        return clips if clips else [(scene_start, scene_end)]

    # =========================================================================
    # FRAME & AUDIO EXTRACTION
    # =========================================================================

    def sample_frames(
        self,
        video_path: str,
        t_start: float,
        t_end: float,
        fps: Optional[int] = None
    ) -> List[np.ndarray]:
        """
        Extract frames uniformly from [t_start, t_end].

        Returns:
            List of RGB numpy arrays
        """
        if fps is None:
            fps = self.frame_sample_rate

        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = max(1, int(video_fps / fps))

        start_frame = int(t_start * video_fps)
        end_frame   = int(t_end   * video_fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        current_frame = start_frame
        while current_frame < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            if (current_frame - start_frame) % frame_interval == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            current_frame += 1

        cap.release()
        return frames

    def extract_audio_segment(
        self,
        video_path: str,
        t_start: float,
        t_end: float,
        sample_rate: int = 16000
    ) -> np.ndarray:
        """Extract audio waveform from [t_start, t_end]."""
        audio, _ = librosa.load(
            video_path,
            sr=sample_rate,
            offset=t_start,
            duration=t_end - t_start
        )
        return audio

    # =========================================================================
    # MAIN ENTRY POINT
    # =========================================================================

    def decompose_video(
        self,
        video_path: str,
        video_id: str,
        extract_frames: bool = True,
        extract_audio: bool = True
    ) -> Dict[str, List[VideoSegment]]:
        """
        Decompose a video into the full hierarchy: Video -> Scenes -> Clips.

        Args:
            video_path:     Path to the video file
            video_id:       Unique identifier
            extract_frames: Extract RGB frames per clip
            extract_audio:  Extract audio waveform per clip

        Returns:
            {"video": [...], "scenes": [...], "clips": [...]}
        """
        print(f"\n{'='*60}")
        print(f"Hierarchical decomposition: {video_id}")
        print(f"{'='*60}")

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS)
        duration     = total_frames / fps
        cap.release()

        hierarchy = {"video": [], "scenes": [], "clips": []}

        # ── Level 1: Full video ──────────────────────────────────────────────
        hierarchy["video"].append(VideoSegment(
            video_id=video_id,
            segment_type="video",
            segment_id=video_id,
            t_start=0.0,
            t_end=duration,
            duration=duration
        ))
        print(f"[OK] Video: {duration:.2f}s")

        # ── Level 2: Scenes ──────────────────────────────────────────────────
        scenes = self.detect_scenes(video_path)

        for scene_idx, (scene_start, scene_end) in enumerate(scenes):
            scene_id = f"{video_id}_scene_{scene_idx}"

            hierarchy["scenes"].append(VideoSegment(
                video_id=video_id,
                segment_type="scene",
                segment_id=scene_id,
                t_start=scene_start,
                t_end=scene_end,
                duration=scene_end - scene_start,
                parent_id=video_id
            ))

            # ── Level 3: Clips ───────────────────────────────────────────────
            clip_boundaries = self.extract_clips_by_motion(
                video_path, scene_start, scene_end
            )

            for clip_idx, (clip_start, clip_end) in enumerate(clip_boundaries):
                clip_id = f"{scene_id}_clip_{clip_idx}"

                frames = None
                if extract_frames:
                    frames = self.sample_frames(video_path, clip_start, clip_end)

                # print(f"  Clip {clip_id}: {len(frames) if frames else 0} frames "
                #       f"[{clip_start:.1f}s – {clip_end:.1f}s]")

                audio = None
                if extract_audio:
                    audio = self.extract_audio_segment(video_path, clip_start, clip_end)

                hierarchy["clips"].append(VideoSegment(
                    video_id=video_id,
                    segment_type="clip",
                    segment_id=clip_id,
                    t_start=clip_start,
                    t_end=clip_end,
                    duration=clip_end - clip_start,
                    parent_id=scene_id,
                    frames=frames,
                    audio=audio
                ))

        print(f"\n{'='*60}")
        print(f"Decomposition summary:")
        print(f"  - Duration : {duration:.2f}s")
        print(f"  - Scenes   : {len(hierarchy['scenes'])}")
        print(f"  - Clips    : {len(hierarchy['clips'])}")
        if extract_frames and hierarchy['clips']:
            clips_with_frames = [c for c in hierarchy['clips'] if c.frames]
            if clips_with_frames:
                avg_frames = np.mean([len(c.frames) for c in clips_with_frames])
                print(f"  - Avg frames/clip: {avg_frames:.1f}")
        print(f"{'='*60}\n")

        return hierarchy
