import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from skimage.feature import hog
from skimage import io, transform


class DeepfakeDetectionModel:

    def __init__(self, n_estimators=100, n_jobs=-1):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=15,
            random_state=42,
            n_jobs=n_jobs,
            verbose=1
        )

        self.hog_params = {
            'orientations': 9,
            'pixels_per_cell': (8, 8),
            'cells_per_block': (2, 2),
            'block_norm': 'L2-Hys'
        }

        self.img_size = (224, 224)

    def extract_features(self, image_path):
        img = io.imread(image_path)

        if len(img.shape) == 3:
            from skimage.color import rgb2gray
            img = rgb2gray(img)

        img = transform.resize(img, self.img_size, preserve_range=True)

        img = img / 255.0 if img.max() > 1 else img

        features, _ = hog(
            img,
            orientations=self.hog_params['orientations'],
            pixels_per_cell=self.hog_params['pixels_per_cell'],
            cells_per_block=self.hog_params['cells_per_block'],
            block_norm=self.hog_params['block_norm'],
            visualize=True
        )

        return features

    def extract_batch_features(self, image_paths):
        features_list = []

        for img_path in image_paths:
            try:
                features = self.extract_features(img_path)
                features_list.append(features)
            except Exception as e:
                print(f"Warning: Could not process {img_path}: {e}")

        return np.array(features_list)

    def train(self, X_train, y_train):
        print("🚀 Training Random Forest classifier...")
        self.model.fit(X_train, y_train)
        print("✓ Training completed!")

    def predict(self, features):
        return self.model.predict_proba(features)[:, 1]

    def predict_single(self, image_path):
        features = self.extract_features(image_path)
        features = features.reshape(1, -1)
        return self.predict(features)[0]

    def save(self, model_path):
        joblib.dump(self, model_path)
        print(f"✓ Model saved to {model_path}")

    @staticmethod
    def load(model_path):
        return joblib.load(model_path)


# ✅ IMPORTANT: This MUST be OUTSIDE the class
def create_deepfake_model(n_estimators=100, n_jobs=-1):
    return DeepfakeDetectionModel(
        n_estimators=n_estimators,
        n_jobs=n_jobs
    )


if __name__ == "__main__":
    print("🔨 Creating deepfake detection model...")
    model = create_deepfake_model()
    print("✓ Model created successfully!")