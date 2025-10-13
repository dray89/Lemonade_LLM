from lemonade_cli import LemonadeCLI
from typing import Optional, Union
from update_lemonade_models import scrape_lemonade_models as update_lemonade_models
from huggingface_hub import hf_hub_download

class HuggingFace:
    def __init__(self, model_name: str):
        self.model_name: str = model_name
        self.cli = LemonadeCLI()

    def get_hf_model_path(self, model_name: str, model_paths_json: Optional[Union[str, bytes, os.PathLike]]="./models/lemonade_models.json"):
        if not self.model_exists():
            raise ValueError(f"Model {model_name} is not available in lemonade-server-dev.")

        if not self.model_downloaded():
            self.pull_model(model_name)

        model_paths = self.read_lemonade_models(model_paths_json)

        if self.model_name not in model_paths:
            update_lemonade_models()
            model_paths = self.read_lemonade_models(model_paths_json)
        try:
            return model_paths.get(self.model_name).get("hf_model_path")
        except Exception as e:
            return 

    def load_genai_config(self, model_path: str, 
                                genai_filename: Optional[str] = "genai_config.json", 
                                cache_dir: Optional[str] = None,
                                local_dir: Optional[str] = None, 
                                local_files_only: Optional[bool] = False):

        try:
        # This resolves the exact path to the file inside the snapshot
            genai_config_path = hf_hub_download(repo_id=model_path, 
                                                filename=genai_filename, 
                                                cache_dir=cache_dir,
                                                local_dir=local_dir, 
                                                local_files_only=local_files_only)

            with open(genai_config_path, "r") as f:
                return json.load(f)

        except FileNotFoundError as e:
                raise FileNotFoundError(f"Line No: 52 in lemonade_api.py:" 
                                        f"Unable to find file {genai_config_path} with error: {e}")
