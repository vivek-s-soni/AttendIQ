import os
import pickle

import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Build paths relative to this script so it works identically on Windows and Linux
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_PATH = os.path.join(BASE_DIR, "embeddings.pkl")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def pick_largest_face(faces):
    """If an image has multiple faces, pick the one with the largest bounding box."""
    return max(
        faces,
        key=lambda f: max(0.0, f.bbox[2] - f.bbox[0]) * max(0.0, f.bbox[3] - f.bbox[1]),
    )


def main() -> None:
    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")

    print("Loading InsightFace (buffalo_l, CPUExecutionProvider)...")
    face_app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"],
        allowed_modules=["detection", "recognition"],
    )
    face_app.prepare(ctx_id=-1, det_size=(640, 640))

    embeddings: dict[str, list[np.ndarray]] = {}

    people = sorted(
        name for name in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, name))
    )

    if not people:
        raise RuntimeError(f"No person subfolders found inside {DATASET_DIR}")

    for person in people:
        person_dir = os.path.join(DATASET_DIR, person)
        person_vectors: list[np.ndarray] = []

        files = sorted(
            f for f in os.listdir(person_dir)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        )

        for filename in files:
            img_path = os.path.join(person_dir, filename)
            img = cv2.imread(img_path)
            if img is None:
                print(f"[WARN] Could not read image: {person}/{filename}")
                continue

            faces = face_app.get(img)
            if not faces:
                print(f"[WARN] No face detected in: {person}/{filename}")
                continue

            if len(faces) > 1:
                print(f"[INFO] Multiple faces in {person}/{filename}; using largest face.")

            face = pick_largest_face(faces)
            emb = getattr(face, "normed_embedding", None)
            if emb is None:
                emb = face.embedding
            emb = np.asarray(emb, dtype=np.float32)

            norm = float(np.linalg.norm(emb))
            if norm > 0:
                emb = emb / norm

            person_vectors.append(emb)
            print(f"[OK] {person}/{filename} -> 512-d embedding added")

        if person_vectors:
            embeddings[person] = person_vectors
        else:
            print(f"[WARN] No valid faces found for '{person}', skipping.")

    if not embeddings:
        raise RuntimeError("No embeddings were extracted from any image in dataset/.")

    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(embeddings, f)

    print("\nTraining complete!")
    print(f"Saved {OUTPUT_PATH}")
    for person, vecs in embeddings.items():
        print(f"  - {person}: {len(vecs)} embedding(s)")


if __name__ == "__main__":
    main()
