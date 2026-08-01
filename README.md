# California Housing Price Predictor (Dockerized)

Trains a Random Forest Regressor on the California Housing dataset (with `RandomizedSearchCV` hyperparameter tuning), then serves predictions through a Gradio web app, all running in Docker containers.

## Project structure

```
docker-housing/
├── train.py                # Trains the model, saves it to /app/output
├── app.py                  # Gradio app that loads the trained model and serves predictions
├── requirements-train.txt  # Dependencies for training
├── requirements-serve.txt  # Dependencies for serving (smaller, no pandas/datasets)
├── Dockerfile.train        # Image for training
├── Dockerfile.serve        # Image for serving
├── docker-compose.yml      # Orchestrates both containers
└── .dockerignore
```

## Requirements

- Docker Desktop installed and running

## Usage

### Option A: docker-compose (recommended, runs both stages)

```bash
docker-compose up --build
```

This builds and runs the training container first (which saves the model into a shared `output/` folder), then starts the serving container, which loads that model and exposes a Gradio interface.

Once running, open **http://localhost:7860** in your browser to use the predictor.

### Option B: Run each stage manually

**Train:**
```bash
docker build -f Dockerfile.train -t housing-trainer .
docker run -v $(pwd)/output:/app/output housing-trainer
```

**Serve:**
```bash
docker build -f Dockerfile.serve -t housing-app .
docker run -p 7860:7860 -v $(pwd)/output:/app/model housing-app
```

Then open **http://localhost:7860**.

## What this demonstrates

- Splitting training and serving into separate containers with different dependencies
- Sharing data between containers via a mounted volume
- Exposing a container's port to your host machine (`-p 7860:7860` or `ports:` in compose)
- Using `docker-compose` to orchestrate a multi-container pipeline
