import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

class WeatherPredictor:
    def __init__(self, api_key, base_url="http://api.openweathermap.org/data/2.5"):
        """
        Initialize Weather Predictor with API credentials
        
        Args:
            api_key (str): OpenWeatherMap API key
            base_url (str): Base URL for weather API
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def fetch_current_weather(self, city, country_code=None):
        """
        Fetch current weather data for a city
        
        Args:
            city (str): City name
            country_code (str): Optional country code (e.g., 'US', 'IN')
        
        Returns:
            dict: Weather data
        """
        location = city
        if country_code:
            location = f"{city},{country_code}"
            
        url = f"{self.base_url}/weather"
        params = {
            'q': location,
            'appid': self.api_key,
            'units': 'metric'
        }
        
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching weather data: {e}")
            return None
    
    def fetch_forecast(self, city, country_code=None, days=5):
        """
        Fetch weather forecast data
        
        Args:
            city (str): City name
            country_code (str): Optional country code
            days (int): Number of days to forecast (max 5 for free API)
        
        Returns:
            dict: Forecast data
        """
        location = city
        if country_code:
            location = f"{city},{country_code}"
            
        url = f"{self.base_url}/forecast"
        params = {
            'q': location,
            'appid': self.api_key,
            'units': 'metric',
            'cnt': days * 8  # 8 forecasts per day (3-hour intervals)
        }
        
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching forecast data: {e}")
            return None
    
    def process_weather_data(self, weather_data):
        """
        Process raw weather data into features
        
        Args:
            weather_data (dict): Raw weather data from API
            
        Returns:
            dict: Processed features
        """
        if not weather_data:
            return None
            
        features = {
            'temperature': weather_data['main']['temp'],
            'feels_like': weather_data['main']['feels_like'],
            'humidity': weather_data['main']['humidity'],
            'pressure': weather_data['main']['pressure'],
            'visibility': weather_data.get('visibility', 10000) / 1000,  # Convert to km
            'wind_speed': weather_data.get('wind', {}).get('speed', 0),
            'wind_deg': weather_data.get('wind', {}).get('deg', 0),
            'cloudiness': weather_data['clouds']['all'],
            'weather_id': weather_data['weather'][0]['id'],
            'hour': datetime.now().hour,
            'month': datetime.now().month,
            'day_of_year': datetime.now().timetuple().tm_yday
        }
        
        # Add rain/snow data if available
        features['rain_1h'] = weather_data.get('rain', {}).get('1h', 0)
        features['snow_1h'] = weather_data.get('snow', {}).get('1h', 0)
        
        return features
    
    def create_synthetic_dataset(self, cities, samples_per_city=100):
        """
        Create a synthetic dataset by fetching weather data for multiple cities
        and generating variations for training
        
        Args:
            cities (list): List of cities to fetch data from
            samples_per_city (int): Number of synthetic samples per city
            
        Returns:
            pd.DataFrame: Training dataset
        """
        all_data = []
        
        print("Fetching weather data for training...")
        for city in cities:
            print(f"Processing {city}...")
            
            # Get current weather
            current_weather = self.fetch_current_weather(city)
            if not current_weather:
                continue
                
            base_features = self.process_weather_data(current_weather)
            if not base_features:
                continue
            
            # Create variations of the data for training
            for _ in range(samples_per_city):
                # Add some noise to create variations
                features = base_features.copy()
                
                # Add realistic variations
                features['temperature'] += np.random.normal(0, 3)
                features['humidity'] += np.random.normal(0, 10)
                features['pressure'] += np.random.normal(0, 5)
                features['wind_speed'] += np.random.normal(0, 2)
                features['cloudiness'] += np.random.normal(0, 20)
                
                # Clamp values to realistic ranges
                features['humidity'] = np.clip(features['humidity'], 0, 100)
                features['pressure'] = np.clip(features['pressure'], 950, 1050)
                features['wind_speed'] = np.clip(features['wind_speed'], 0, 50)
                features['cloudiness'] = np.clip(features['cloudiness'], 0, 100)
                
                # Create target variable (next hour temperature)
                # Simple model: next temp depends on current conditions
                next_temp = (features['temperature'] + 
                           np.random.normal(0, 1) +  # Random variation
                           (features['cloudiness'] - 50) * -0.01 +  # Cloud effect
                           (features['wind_speed'] - 10) * -0.1)  # Wind effect
                
                features['next_temperature'] = next_temp
                all_data.append(features)
        
        df = pd.DataFrame(all_data)
        print(f"Created dataset with {len(df)} samples")
        return df
    
    def train_model(self, df, target_column='next_temperature', model_type='random_forest'):
        """
        Train the ML model
        
        Args:
            df (pd.DataFrame): Training data
            target_column (str): Target variable column name
            model_type (str): Type of model ('random_forest' or 'linear_regression')
        """
        # Prepare features and target
        feature_columns = [col for col in df.columns if col != target_column]
        X = df[feature_columns]
        y = df[target_column]
        
        # Store feature columns for later use
        self.feature_columns = feature_columns
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        if model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        else:
            self.model = LinearRegression()
        
        print(f"Training {model_type} model...")
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test_scaled)
        
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nModel Performance:")
        print(f"Mean Absolute Error: {mae:.2f}°C")
        print(f"Root Mean Square Error: {rmse:.2f}°C")
        print(f"R² Score: {r2:.4f}")
        
        return {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'predictions': y_pred,
            'actual': y_test
        }
    
    def predict_weather(self, city, country_code=None):
        """
        Predict weather for a given city
        
        Args:
            city (str): City name
            country_code (str): Optional country code
            
        Returns:
            dict: Prediction results
        """
        if not self.model or not self.feature_columns:
            raise ValueError("Model not trained. Please train the model first.")
        
        # Fetch current weather
        current_weather = self.fetch_current_weather(city, country_code)
        if not current_weather:
            return None
        
        # Process features
        features = self.process_weather_data(current_weather)
        if not features:
            return None
        
        # Create feature vector
        feature_vector = []
        for col in self.feature_columns:
            feature_vector.append(features.get(col, 0))
        
        # Scale features
        feature_vector = np.array(feature_vector).reshape(1, -1)
        feature_vector_scaled = self.scaler.transform(feature_vector)
        
        # Make prediction
        prediction = self.model.predict(feature_vector_scaled)[0]
        
        return {
            'city': city,
            'current_temperature': features['temperature'],
            'predicted_next_temperature': prediction,
            'current_conditions': current_weather['weather'][0]['description'],
            'timestamp': datetime.now().isoformat()
        }
    
    def save_model(self, filepath):
        """Save the trained model and scaler"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model and scaler"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        print(f"Model loaded from {filepath}")

def main():
    """
    Example usage of the WeatherPredictor class
    """
    # You need to get your API key from: https://openweathermap.org/api
    API_KEY = "ab266199339e6a732094eac05d775083"
    
    # Initialize predictor
    predictor = WeatherPredictor(API_KEY)
    
    # Cities for training data
    training_cities = [
        "London", "New York", "Tokyo", "Mumbai", "Sydney",
        "Paris", "Berlin", "Moscow", "Beijing", "Cairo"
    ]
    
    try:
        # Create training dataset
        df = predictor.create_synthetic_dataset(training_cities, samples_per_city=50)
        
        # Train model
        results = predictor.train_model(df, model_type='random_forest')
        
        # Save model
        predictor.save_model('weather_model.pkl')
        
        # Make predictions
        test_cities = ["Bengaluru", "Chennai", "Delhi"]
        
        print("\n" + "="*50)
        print("WEATHER PREDICTIONS")
        print("="*50)
        
        for city in test_cities:
            prediction = predictor.predict_weather(city, "IN")
            if prediction:
                print(f"\n📍 {prediction['city']}:")
                print(f"   Current: {prediction['current_temperature']:.1f}°C")
                print(f"   Predicted Next Hour: {prediction['predicted_next_temperature']:.1f}°C")
                print(f"   Conditions: {prediction['current_conditions']}")
                
                temp_change = prediction['predicted_next_temperature'] - prediction['current_temperature']
                if temp_change > 0:
                    print(f"   📈 Expected to warm by {temp_change:.1f}°C")
                elif temp_change < 0:
                    print(f"   📉 Expected to cool by {abs(temp_change):.1f}°C")
                else:
                    print(f"   ➡️ Temperature expected to remain stable")
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure to:")
        print("1. Replace 'YOUR_OPENWEATHERMAP_API_KEY_HERE' with your actual API key")
        print("2. Install required packages: pip install requests pandas scikit-learn joblib")
        print("3. Get free API key from: https://openweathermap.org/api")

if __name__ == "__main__":
    main()