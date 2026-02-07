from huggingface_hub import HfApi, create_repo

HF_MODEL = "john-jdoss/jdoss-wellness-rf-model"
MODEL_PATH = "models/best_wellness_model.pkl"

create_repo(repo_id=HF_MODEL, repo_type="model", exist_ok=True)

api = HfApi()
api.upload_file(
    path_or_fileobj=MODEL_PATH,
    path_in_repo="best_wellness_model.pkl",
    repo_id=HF_MODEL,
    repo_type="model"
)

print("Model pushed to Hugging Face.")
