from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="LightwheelAI/lightwheel_tasks",
    repo_type="dataset",
    allow_patterns="lightwheel_robocasa_tasks_g1_wbc/BeverageOrganization/*",
    local_dir="./lightwheel_data",
    local_dir_use_symlinks=False
)
