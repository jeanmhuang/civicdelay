# CivicDelay

CivicDelay is an interactive data science study of Chicago 311 resolution times. It fetches public service-request records, explores geographic and category-level delay patterns, and trains an explainable ridge-regression baseline directly in the browser.

## What it demonstrates

- API ingestion and defensive data validation
- Exploratory analysis of a long-tailed operational outcome
- Geographic and distribution visualization with Canvas
- Feature engineering for request type, arrival time, weekend, and season
- Train/test evaluation against a median baseline
- Transparent model effects and explicit limitations
- Resilient offline behavior with clearly labeled simulated demo data

## Method

Resolution time is the number of hours between request creation and closure, capped at 720 hours. Every fifth valid row is reserved for testing. The model predicts `log(1 + resolution hours)` using ridge regression, then reports mean absolute error in hours on the held-out sample.

Model effects are associations, not causal estimates. The live API sample is recent and limited, so the dashboard should not be used to rank neighborhoods or evaluate agency performance.

## Run

Open `index.html` or serve the folder with a static server. No build step, API key, or backend is required.

## Data

Data source: City of Chicago open data portal, 311 Service Requests dataset. When the public API is unreachable, CivicDelay uses a deterministic simulated sample and labels it **Offline demo data**.
