# AI-Powered Artwork Price Prediction

## Project Overview
This project is an advanced AI system designed to predict artwork auction prices. It combines **Computer Vision** (to analyze visual features of the art) with **Machine Learning** (to analyze metadata and market trends).

The system was built to address the following key objectives:
- **Visual Analysis**: Extracting style, color, and composition features using ResNet50.
- **Metadata Integration**: Utilizing dimensions, medium, provenance, and artist reputation.
- **Market Analysis**: Incorporating temporal market trends using **ARIMA models**.
- **Ensemble Prediction**: Combining Random Forest, XGBoost, and Neural Networks for robust valuation.

## Features
- **Data Collection**: Automated image downloading and verification.
- **Synthetic Augmentation**: Smart generation of missing metadata (Dimensions, Provenance) to simulate a complete dataset.
- **Advanced Modeling**: Stacking ensemble of RF, XGBoost, and MLP.
- **Deployment**: Flask REST API with a responsive Web Interface.

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository_url>
   cd "Artwork price prediction"
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Prerequisites**:
   - Python 3.8+
   - Internet connection (for downloading pre-trained ResNet weights).

## Usage

### 1. Run the Web Application
To start the valuation interface:
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000`.

### 2. Retrain Models (Optional)
If you want to regenerate data or retrain models:
```bash
# 1. Download Images (if needed)
python scripts/download_images.py

# 2. Extract Visual Features
python scripts/extract_features_v2.py

# 3. Generate Synthetic Metadata
python scripts/generate_synthetic_data.py

# 4. Generate Market Index (ARIMA)
python scripts/market_arima.py

# 5. Update Dataset
python scripts/update_data_with_market.py

# 6. Train Final Models
python scripts/train_final_model.py
```

## File Structure
- `app.py`: Flask Application entry point.
- `templates/index.html`: Web Interface.
- `scripts/`: Python scripts for data processing and training.
- `models/`: Saved models (.pkl, .json, .keras) and scalers.
- `images/`: Downloaded artwork images.
- `artworks_*.csv`: Data files (original, processed, augmented).