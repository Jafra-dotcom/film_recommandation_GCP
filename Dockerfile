FROM python:3.10-slim

WORKDIR /app

# Installer dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code
COPY src ./src

# Copier les assets nécessaires au runtime
COPY models ./models
COPY data ./data
COPY artifacts ./artifacts

# Exposer le port interne
EXPOSE 8081

# Lancer l'API
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8081"]

