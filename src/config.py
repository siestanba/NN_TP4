from pathlib import Path


class Config:
    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[1]  # pour remonter a la racine

        container_data_dir = Path("/workspace/data")
        self.data_dir = container_data_dir if container_data_dir.exists() else self.project_root / "data"
        self.train_csv = self.data_dir / "train.csv"
        self.test_csv = self.data_dir / "test.csv"
        self.train_images_dir = self.data_dir / "train"
        self.test_images_dir = self.data_dir / "test"

        container_outputs_dir = Path("/workspace/outputs")
        self.outputs_dir = container_outputs_dir if container_outputs_dir.exists() else self.project_root / "outputs"
        self.checkpoints_dir = self.outputs_dir / "checkpoints"
        self.logs_dir = self.outputs_dir / "logs"
        self.submissions_dir = self.outputs_dir / "submissions"
        self.label_mapping_path = self.checkpoints_dir / "label_mapping.json"
        self.history_csv_path = self.logs_dir / "train_history.csv"
        self.curves_png_path = self.logs_dir / "training_curves.png"

        self.image_size = 224
        self.batch_size = 64
        self.num_workers = 6
        self.epochs = 80
        self.learning_rate = 5e-4
        self.weight_decay = 1e-4

        self.val_ratio = 0.2
        self.seed = 42
