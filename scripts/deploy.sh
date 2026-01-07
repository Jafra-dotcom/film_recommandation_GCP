#!/bin/bash
PROJECT_ID=$1

gcloud builds submit --tag gcr.io/$PROJECT_ID/movie-reco
gcloud run deploy movie-reco \
  --image gcr.io/$PROJECT_ID/movie-reco \
  --platform managed \
  --region europe-west1 \
  --allow-unauthenticated
