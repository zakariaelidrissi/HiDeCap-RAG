import torch
from transformers import (
    AutoProcessor, 
    AutoModelForCausalLM, 
    AutoTokenizer, 
    LlavaNextProcessor, 
    LlavaNextForConditionalGeneration,
    BitsAndBytesConfig,
    CLIPProcessor, 
    CLIPModel,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Blip2Processor, 
    Blip2ForConditionalGeneration
)
from dataStructures.data_structures import Models
from sentence_transformers import SentenceTransformer, CrossEncoder

class LoadModel:

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def loadModel(self, model_name: str = Models.LLAMA3_MODEL, model_path: str = Models.LLAMA3_MODEL_PATH):

        if model_name == Models.LLAMA3_MODEL or model_name == Models.SHARE_CAPTIONER_MODEL:
            processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=True
            )

            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto",
                trust_remote_code=True
            )
            model.eval()
            
            return processor, model
        elif model_name == Models.BLIP2_MODEL:
            processor = Blip2Processor.from_pretrained(model_path)
            model = Blip2ForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            ).to(self.device)
            model.eval()

            return processor, model
        elif model_name == Models.VIDEO_LLAVA_7B_MODEL:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True
            )

            processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=True
            )

            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto",
                trust_remote_code=True
            )

            model.eval()

            return tokenizer, processor, model
        elif model_name == Models.LLAVA_NEXT_7B_MODEL:
            processor = LlavaNextProcessor.from_pretrained(
                model_path,
                trust_remote_code=True
            )

            model = LlavaNextForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto",
                trust_remote_code=True
            )

            model.eval()

            return processor, model
        elif model_name == Models.LLAVA_NEXT_34B_MODEL:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )

            processor = LlavaNextProcessor.from_pretrained(
                model_path,
                # local_files_only=True,
                trust_remote_code=True
            )

            model = LlavaNextForConditionalGeneration.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                device_map="auto",
                # local_files_only=True,
                trust_remote_code=True
            )

            model.eval()

            return processor, model
        elif model_name == Models.SENTENCE_TRANSFORMER_MODEL:
            model = SentenceTransformer(
                model_path,
                device=self.device
            )

            return model
        elif model_name == Models.CLIP_MODEL :
            processor = CLIPProcessor.from_pretrained(model_path)
            model = CLIPModel.from_pretrained(
                model_path
            ).to(self.device)

            model.eval()

            return processor, model
        elif model_name == Models.WHISPER_MODEL :
            processor = WhisperProcessor.from_pretrained(model_path)
            model = WhisperForConditionalGeneration.from_pretrained(
                model_path
            ).to(self.device)

            model.eval()

            return processor, model
        elif model_name == Models.CROSS_ENCODER_MODEL:
            model = CrossEncoder(
                model_path,
                device=self.device
            )

            return model
        else:
            return
