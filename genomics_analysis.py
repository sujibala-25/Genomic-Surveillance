# genomics_analysis.py
# Genomics Surveillance System Backend
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# For downloading dataset from Kaggle
try:
    import kagglehub
    print("Kagglehub available for dataset download")
except ImportError:
    print("Kagglehub not available. Please install with: pip install kagglehub")

class GenomicsSurveillanceSystem:
    """
    Enhanced AI-powered Genomics Surveillance System for monitoring pathogen evolution
    """
    def __init__(self, pathogen_type='sars-cov-2'):
        self.data = None
        self.variant_classifier = None
        self.risk_predictor = None
        self.resistance_predictor = None
        self.anomaly_detector = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.variant_clusters = None
        self.pathogen_type = pathogen_type
        self.analysis_results = {}
        
        # Configure features based on pathogen type
        if self.pathogen_type == 'sars-cov-2':
            self.features = {
                'mutation_features': ['spike_mutations', 'nucleocapsid_mutations', 'envelope_mutations', 'membrane_mutations'],
                'additional_features': ['gc_content', 'sequence_length', 'quality_score'],
                'risk_features': ['transmissibility', 'severity', 'immune_escape'],
                'variant_col': 'variant',
                'location_col': 'country'
            }
        elif self.pathogen_type == 'antibiotic-resistant-bacteria':
            self.features = {
                'mutation_features': ['resistance_genes_count', 'mutation_count'],
                'additional_features': ['plasmid_count', 'quality_score'],
                'risk_features': ['mic_value', 'transmissibility'],
                'variant_col': 'resistance_type',
                'location_col': 'country',
                'antibiotic_cols': ['penicillin_resistance', 'cephalosporin_resistance', 'carbapenem_resistance', 
                                   'fluoroquinolone_resistance', 'aminoglycoside_resistance']
            }
        else:
            raise ValueError("Invalid pathogen type. Choose 'sars-cov-2' or 'antibiotic-resistant-bacteria'")

    def download_dataset(self):
        """
        Download pathogen genomics dataset from Kaggle using kagglehub
        """
        try:
            if self.pathogen_type == 'sars-cov-2':
                path = kagglehub.dataset_download("paultimothymooney/coronavirus-genome-sequence")
            else:
                path = kagglehub.dataset_download("antoniopms/bacterial-genomes-antibiotic-resistance")
            print(f"Dataset downloaded to: {path}")
            return path
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            return None

    def load_sample_data(self):
        """
        Create enhanced sample genomic surveillance data for demonstration
        """
        np.random.seed(42)
        n_samples = 5000
        
        if self.pathogen_type == 'sars-cov-2':
            return self._generate_sars_cov_2_data(n_samples)
        else:
            return self._generate_bacteria_data(n_samples)
    
    def _generate_sars_cov_2_data(self, n_samples):
        """Generate enhanced sample SARS-CoV-2 data"""
        data = {
            'sequence_id': [f"SEQ_{i:05d}" for i in range(n_samples)],
            'collection_date': pd.date_range('2020-01-01', periods=n_samples, freq='D'),
            'country': np.random.choice(['USA', 'UK', 'India', 'Brazil', 'Germany', 'France', 'Italy'], n_samples),
            'spike_mutations': np.random.randint(0, 50, n_samples),
            'nucleocapsid_mutations': np.random.randint(0, 20, n_samples),
            'envelope_mutations': np.random.randint(0, 10, n_samples),
            'membrane_mutations': np.random.randint(0, 15, n_samples),
            'gc_content': np.random.normal(38.0, 2.0, n_samples),
            'sequence_length': np.random.normal(29903, 500, n_samples),
            'quality_score': np.random.uniform(0.7, 1.0, n_samples),
        }
        
        # Create variant labels based on mutation patterns
        variants = []
        risk_scores = []
        for i in range(n_samples):
            spike_mut = data['spike_mutations'][i]
            nc_mut = data['nucleocapsid_mutations'][i]
            if spike_mut > 30:
                variant = 'Omicron'
                risk = np.random.uniform(0.6, 0.9)
            elif spike_mut > 20:
                variant = 'Delta'
                risk = np.random.uniform(0.7, 1.0)
            elif spike_mut > 10:
                variant = 'Alpha'
                risk = np.random.uniform(0.5, 0.8)
            elif spike_mut > 5:
                variant = 'Beta'
                risk = np.random.uniform(0.4, 0.7)
            else:
                variant = 'Original'
                risk = np.random.uniform(0.2, 0.5)
            variants.append(variant)
            risk_scores.append(risk)
        
        data['variant'] = variants
        data['risk_score'] = risk_scores
        data['transmissibility'] = np.random.uniform(0.3, 1.0, n_samples)
        data['severity'] = np.random.uniform(0.2, 0.9, n_samples)
        data['immune_escape'] = np.random.uniform(0.1, 0.8, n_samples)
        
        self.data = pd.DataFrame(data)
        print(f"Enhanced SARS-CoV-2 genomic surveillance data created with {len(self.data)} sequences")
        return self.data
    
    def _generate_bacteria_data(self, n_samples):
        """Generate enhanced sample antibiotic-resistant bacteria data"""
        data = {
            'sequence_id': [f"BACT_{i:05d}" for i in range(n_samples)],
            'collection_date': pd.date_range('2020-01-01', periods=n_samples, freq='D'),
            'country': np.random.choice(['USA', 'UK', 'India', 'Brazil', 'Germany', 'France', 'Italy'], n_samples),
            'resistance_genes_count': np.random.randint(0, 20, n_samples),
            'mutation_count': np.random.randint(0, 100, n_samples),
            'plasmid_count': np.random.randint(0, 5, n_samples),
            'quality_score': np.random.uniform(0.7, 1.0, n_samples),
        }
        
        # Create resistance types based on gene patterns
        resistance_types = []
        risk_scores = []
        for i in range(n_samples):
            gene_count = data['resistance_genes_count'][i]
            mut_count = data['mutation_count'][i]
            
            if gene_count > 15:
                res_type = 'XDR'  # Extensively Drug-Resistant
                risk = np.random.uniform(0.8, 1.0)
            elif gene_count > 10:
                res_type = 'MDR'  # Multi-Drug Resistant
                risk = np.random.uniform(0.6, 0.9)
            elif gene_count > 5:
                res_type = 'ESBL'  # Extended-Spectrum Beta-Lactamase
                risk = np.random.uniform(0.4, 0.7)
            elif gene_count > 2:
                res_type = 'MRSA'  # Methicillin-Resistant Staphylococcus aureus
                risk = np.random.uniform(0.3, 0.6)
            else:
                res_type = 'Sensitive'
                risk = np.random.uniform(0.1, 0.4)
            
            resistance_types.append(res_type)
            risk_scores.append(risk)
        
        data['resistance_type'] = resistance_types
        data['risk_score'] = risk_scores
        data['mic_value'] = np.random.uniform(0.5, 256, n_samples)  # Minimum Inhibitory Concentration
        data['transmissibility'] = np.random.uniform(0.2, 0.9, n_samples)
        
        # Add antibiotic resistance profiles
        antibiotics = ['penicillin', 'cephalosporin', 'carbapenem', 'fluoroquinolone', 'aminoglycoside']
        for ab in antibiotics:
            resistance = []
            for i in range(n_samples):
                gene_count = data['resistance_genes_count'][i]
                if gene_count > 15:
                    res_prob = 0.95
                elif gene_count > 10:
                    res_prob = 0.8
                elif gene_count > 5:
                    res_prob = 0.6
                elif gene_count > 2:
                    res_prob = 0.4
                else:
                    res_prob = 0.1
                resistance.append(np.random.choice([0, 1], p=[1-res_prob, res_prob]))
            data[f'{ab}_resistance'] = resistance
        
        # Add resistance gene detection
        resistance_genes = ['blaCTX-M', 'mecA', 'NDM-1', 'KPC', 'VIM']
        for gene in resistance_genes:
            presence = []
            for i in range(n_samples):
                gene_count = data['resistance_genes_count'][i]
                if gene_count > 10:
                    pres_prob = 0.7
                elif gene_count > 5:
                    pres_prob = 0.4
                else:
                    pres_prob = 0.1
                presence.append(np.random.choice([0, 1], p=[1-pres_prob, pres_prob]))
            data[f'{gene}_gene'] = presence
        
        self.data = pd.DataFrame(data)
        print(f"Enhanced antibiotic-resistant bacteria data created with {len(self.data)} sequences")
        return self.data

    def preprocess_data(self):
        """
        Enhanced preprocessing of genomic data for ML analysis
        """
        if self.data is None:
            print("No data loaded. Please load data first.")
            return
        
        # Handle missing values
        self.data = self.data.dropna()
        
        # Encode categorical variables
        categorical_cols = [self.features['location_col'], self.features['variant_col']]
        for col in categorical_cols:
            if col in self.data.columns:
                le = LabelEncoder()
                self.data[f'{col}_encoded'] = le.fit_transform(self.data[col])
                self.label_encoders[col] = le
        
        # Create time-based features
        self.data['collection_date'] = pd.to_datetime(self.data['collection_date'])
        self.data['days_since_start'] = (self.data['collection_date'] - self.data['collection_date'].min()).dt.days
        self.data['month'] = self.data['collection_date'].dt.month
        self.data['year'] = self.data['collection_date'].dt.year
        
        # Create mutation ratio features
        if self.pathogen_type == 'antibiotic-resistant-bacteria':
            self.data['mutation_density'] = self.data['mutation_count'] / (self.data['resistance_genes_count'] + 1)
            self.data['plasmid_ratio'] = self.data['plasmid_count'] / (self.data['resistance_genes_count'] + 1)
        
        print("Enhanced data preprocessing completed")

    def perform_variant_clustering(self):
        """
        Enhanced variant clustering with multiple algorithms
        """
        # Select features for clustering
        features = self.features['mutation_features'] + self.features['additional_features']
        if self.pathogen_type == 'antibiotic-resistant-bacteria':
            features += ['mutation_density', 'plasmid_ratio']
        
        X = self.data[features].copy()
        X_scaled = self.scaler.fit_transform(X)
        
        # Perform K-means clustering
        n_clusters = 6
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(X_scaled)
        self.data['kmeans_cluster'] = clusters
        
        # Perform DBSCAN clustering
        dbscan = DBSCAN(eps=0.5, min_samples=5)
        self.data['dbscan_cluster'] = dbscan.fit_predict(X_scaled)
        
        self.variant_clusters = {'kmeans': kmeans, 'dbscan': dbscan}
        
        # Perform PCA for visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        self.data['pca1'] = X_pca[:, 0]
        self.data['pca2'] = X_pca[:, 1]
        
        # Perform t-SNE for visualization
        tsne = TSNE(n_components=2, random_state=42)
        X_tsne = tsne.fit_transform(X_scaled)
        self.data['tsne1'] = X_tsne[:, 0]
        self.data['tsne2'] = X_tsne[:, 1]
        
        print(f"Enhanced variant clustering completed with {n_clusters} K-means clusters")

    def train_variant_classifier(self):
        """
        Train ML model to classify variants based on genomic features
        """
        features = (self.features['mutation_features'] + 
                   self.features['additional_features'] + 
                   [f"{self.features['location_col']}_encoded", 'days_since_start'])
        
        if self.pathogen_type == 'antibiotic-resistant-bacteria':
            features += ['mutation_density', 'plasmid_ratio']
        
        X = self.data[features]
        y = self.data[f"{self.features['variant_col']}_encoded"]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train Random Forest classifier
        self.variant_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.variant_classifier.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.variant_classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Variant Classification Accuracy: {accuracy:.3f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': features,
            'importance': self.variant_classifier.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 5 Most Important Features for Variant Classification:")
        print(feature_importance.head())
        
        return accuracy, feature_importance

    def train_risk_predictor(self):
        """
        Train ML model to predict risk scores
        """
        features = self.features['mutation_features'] + self.features['risk_features']
        if self.pathogen_type == 'antibiotic-resistant-bacteria':
            features += ['mutation_density', 'plasmid_ratio']
        
        X = self.data[features]
        y = self.data['risk_score']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train Gradient Boosting regressor
        self.risk_predictor = GradientBoostingRegressor(n_estimators=100, random_state=42)
        self.risk_predictor.fit(X_train, y_train)
        
        # Evaluate model
        train_score = self.risk_predictor.score(X_train, y_train)
        test_score = self.risk_predictor.score(X_test, y_test)
        print(f"Risk Prediction R² Score - Train: {train_score:.3f}, Test: {test_score:.3f}")
        
        return train_score, test_score

    def train_resistance_predictor(self):
        """
        Train ML model to predict antibiotic resistance for bacteria
        """
        if self.pathogen_type != 'antibiotic-resistant-bacteria':
            print("Resistance prediction is only available for antibiotic-resistant bacteria")
            return None
        
        features = self.features['mutation_features'] + self.features['additional_features']
        features += ['mutation_density', 'plasmid_ratio']
        
        # Predict resistance for each antibiotic
        resistance_models = {}
        for ab in self.features['antibiotic_cols']:
            X = self.data[features]
            y = self.data[ab]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            model = RandomForestClassifier(n_estimators=50, random_state=42)
            model.fit(X_train, y_train)
            
            # Evaluate model
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            print(f"{ab.replace('_', ' ').title()} Prediction Accuracy: {accuracy:.3f}")
            
            resistance_models[ab] = model
        
        self.resistance_predictor = resistance_models
        return resistance_models

    def detect_anomalies(self):
        """
        Detect anomalous sequences using Isolation Forest
        """
        features = self.features['mutation_features'] + self.features['additional_features']
        if self.pathogen_type == 'antibiotic-resistant-bacteria':
            features += ['mutation_density', 'plasmid_ratio']
        
        X = self.data[features].copy()
        X_scaled = self.scaler.fit_transform(X)
        
        # Train Isolation Forest
        self.anomaly_detector = IsolationForest(contamination=0.05, random_state=42)
        anomalies = self.anomaly_detector.fit_predict(X_scaled)
        
        self.data['is_anomaly'] = anomalies
        anomaly_count = (anomalies == -1).sum()
        print(f"\nDetected {anomaly_count} anomalous sequences ({anomaly_count/len(self.data)*100:.1f}%)")
        
        return anomaly_count

    def detect_emerging_variants(self):
        """
        Enhanced detection of potentially emerging variants
        """
        # Identify sequences with unusual mutation patterns
        if self.pathogen_type == 'sars-cov-2':
            mutation_col = 'spike_mutations'
        else:
            mutation_col = 'resistance_genes_count'
            
        high_mutation_threshold = self.data[mutation_col].quantile(0.95)
        recent_threshold = self.data['days_since_start'].quantile(0.8)
        
        emerging_candidates = self.data[
            (self.data[mutation_col] > high_mutation_threshold) &
            (self.data['days_since_start'] > recent_threshold)
        ]
        
        # Also consider anomalies as emerging candidates
        if 'is_anomaly' in self.data.columns:
            anomaly_emerging = self.data[self.data['is_anomaly'] == -1]
            emerging_candidates = pd.concat([emerging_candidates, anomaly_emerging]).drop_duplicates()
        
        variant_col = self.features['variant_col']
        print(f"\nDetected {len(emerging_candidates)} potential emerging {variant_col} sequences")
        
        return emerging_candidates

    def predict_evolution_trends(self):
        """
        Enhanced prediction of evolution trends
        """
        if self.pathogen_type == 'sars-cov-2':
            mutation_col = 'spike_mutations'
        else:
            mutation_col = 'resistance_genes_count'
            
        monthly_trends = self.data.groupby([self.data['collection_date'].dt.to_period('M')]).agg({
            mutation_col: 'mean',
            'risk_score': 'mean',
            'transmissibility': 'mean'
        }).reset_index()
        
        # Add resistance trends for bacteria
        if self.pathogen_type == 'antibiotic-resistant-bacteria':
            for ab in self.features['antibiotic_cols']:
                monthly_trends[ab] = self.data.groupby(self.data['collection_date'].dt.to_period('M'))[ab].mean().values
        
        monthly_trends['period'] = monthly_trends['collection_date'].astype(str)
        
        return monthly_trends

    def create_surveillance_dashboard(self):
        """
        Create enhanced comprehensive surveillance dashboard
        """
        variant_col = self.features['variant_col']
        location_col = self.features['location_col']
        
        if self.pathogen_type == 'sars-cov-2':
            mutation_col = 'spike_mutations'
            title = "Enhanced SARS-CoV-2 Genomics Surveillance Dashboard"
            n_rows = 4
        else:
            mutation_col = 'resistance_genes_count'
            title = "Enhanced Antibiotic-Resistant Bacteria Surveillance Dashboard"
            n_rows = 5
        
        fig = make_subplots(
            rows=n_rows, cols=2,
            subplot_titles=(
                f'{variant_col.title()} Distribution Over Time',
                'Mutation Clustering (t-SNE)',
                'Risk Score Distribution',
                'Geographic Distribution',
                'Evolution Trends',
                'Feature Importance',
                'Anomaly Detection',
                'Resistance Profile' if self.pathogen_type == 'antibiotic-resistant-bacteria' else 'Variant Characteristics'
            ),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]] + 
                  ([[{"secondary_y": False}, {"secondary_y": False}]] if n_rows == 5 else [])
        )
        
        # 1. Variant distribution over time
        variant_counts = self.data.groupby([self.data['collection_date'].dt.to_period('M'), variant_col]).size().unstack(fill_value=0)
        for variant in variant_counts.columns:
            fig.add_trace(
                go.Scatter(
                    x=variant_counts.index.astype(str),
                    y=variant_counts[variant],
                    mode='lines+markers',
                    name=variant,
                    showlegend=True
                ),
                row=1, col=1
            )
        
        # 2. t-SNE clustering (only if columns exist)
        if 'tsne1' in self.data.columns and 'tsne2' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['tsne1'],
                    y=self.data['tsne2'],
                    mode='markers',
                    marker=dict(
                        color=self.data.get('kmeans_cluster', [0]*len(self.data)),
                        colorscale='viridis',
                        size=6
                    ),
                    text=self.data[variant_col] if variant_col in self.data.columns else None,
                    name='Clusters',
                    showlegend=False
                ),
                row=1, col=2
            )
        
        # 3. Risk score by variant
        for variant in self.data[variant_col].unique():
            variant_data = self.data[self.data[variant_col] == variant]
            fig.add_trace(
                go.Box(
                    y=variant_data['risk_score'],
                    name=variant,
                    showlegend=False
                ),
                row=2, col=1
            )
        
        # 4. Geographic distribution
        geo_data = self.data.groupby(location_col).agg({
            'risk_score': 'mean',
            'sequence_id': 'count'
        }).reset_index()
        fig.add_trace(
            go.Scatter(
                x=geo_data[location_col],
                y=geo_data['risk_score'],
                mode='markers',
                marker=dict(
                    size=geo_data['sequence_id']/50,
                    color=geo_data['risk_score'],
                    colorscale='reds'
                ),
                name='Countries',
                showlegend=False
            ),
            row=2, col=2
        )
        
        # 5. Evolution trends
        trends = self.predict_evolution_trends()
        fig.add_trace(
            go.Scatter(
                x=trends['period'],
                y=trends[mutation_col],
                mode='lines+markers',
                name=f'Avg {mutation_col}',
                showlegend=False
            ),
            row=3, col=1
        )
        
        # 6. Feature importance
        if self.variant_classifier:
            _, feature_imp = self.train_variant_classifier()
            fig.add_trace(
                go.Bar(
                    x=feature_imp['importance'][:8],
                    y=feature_imp['feature'][:8],
                    orientation='h',
                    name='Feature Importance',
                    showlegend=False
                ),
                row=3, col=2
            )
        
        # 7. Anomaly detection
        if 'is_anomaly' in self.data.columns:
            anomaly_data = self.data[self.data['is_anomaly'] == -1]
            normal_data = self.data[self.data['is_anomaly'] == 1]
            
            fig.add_trace(
                go.Scatter(
                    x=normal_data[mutation_col],
                    y=normal_data['risk_score'],
                    mode='markers',
                    name='Normal',
                    marker=dict(color='blue', size=6),
                    showlegend=False
                ),
                row=4, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=anomaly_data[mutation_col],
                    y=anomaly_data['risk_score'],
                    mode='markers',
                    name='Anomaly',
                    marker=dict(color='red', size=8),
                    showlegend=False
                ),
                row=4, col=1
            )
        
        # 8. Resistance profile (bacteria only) or Variant characteristics (virus)
        if self.pathogen_type == 'antibiotic-resistant-bacteria':
            # Resistance profile heatmap
            resistance_data = self.data.groupby(variant_col)[self.features['antibiotic_cols']].mean()
            fig.add_trace(
                go.Heatmap(
                    z=resistance_data.values,
                    x=resistance_data.columns,
                    y=resistance_data.index,
                    colorscale='reds',
                    showscale=False
                ),
                row=4, col=2
            )
        else:
            # Variant characteristics
            variant_chars = self.data.groupby(variant_col).agg({
                'spike_mutations': 'mean',
                'transmissibility': 'mean',
                'severity': 'mean'
            }).reset_index()
            
            for i, char in enumerate(['spike_mutations', 'transmissibility', 'severity']):
                fig.add_trace(
                    go.Bar(
                        x=variant_chars[variant_col],
                        y=variant_chars[char],
                        name=char.replace('_', ' ').title(),
                        showlegend=False
                    ),
                    row=4, col=2
                )
        
        fig.update_layout(
            height=1200,
            width=1800,
            margin=dict(l=40, r=40, t=80, b=40),
            title_text=title,
            title_x=0.5
        )
        fig.update_xaxes(tickangle=45)
        return fig

    def generate_surveillance_report(self):
        """
        Generate enhanced comprehensive surveillance report
        """
        variant_col = self.features['variant_col']
        location_col = self.features['location_col']
        
        if self.pathogen_type == 'sars-cov-2':
            pathogen_name = "SARS-CoV-2"
        else:
            pathogen_name = "Antibiotic-Resistant Bacteria"
        
        report = {
            'total_sequences': len(self.data),
            'date_range': f"{self.data['collection_date'].min()} to {self.data['collection_date'].max()}",
            'variants_detected': self.data[variant_col].nunique(),
            'countries_covered': self.data[location_col].nunique(),
            'avg_risk_score': self.data['risk_score'].mean(),
            'high_risk_sequences': len(self.data[self.data['risk_score'] > 0.8]),
            'recent_sequences': len(self.data[self.data['days_since_start'] > self.data['days_since_start'].quantile(0.9)])
        }
        
        # Add anomaly count if available
        if 'is_anomaly' in self.data.columns:
            report['anomalous_sequences'] = (self.data['is_anomaly'] == -1).sum()
        
        # Variant/resistance type summary
        if self.pathogen_type == 'sars-cov-2':
            mutation_col = 'spike_mutations'
        else:
            mutation_col = 'resistance_genes_count'
            
        variant_summary = self.data.groupby(variant_col).agg({
            'sequence_id': 'count',
            'risk_score': 'mean',
            mutation_col: 'mean'
        }).sort_values('sequence_id', ascending=False)
        
        # Antibiotic resistance summary (bacteria only)
        resistance_summary = None
        if self.pathogen_type == 'antibiotic-resistant-bacteria':
            resistance_rates = {}
            for ab in self.features['antibiotic_cols']:
                resistance_rates[ab] = self.data[ab].mean() * 100
            
            # Resistance gene prevalence
            gene_prevalence = {}
            gene_cols = [col for col in self.data.columns if col.endswith('_gene')]
            for gene in gene_cols:
                gene_prevalence[gene] = self.data[gene].mean() * 100
            
            resistance_summary = {
                'resistance_rates': resistance_rates,
                'gene_prevalence': gene_prevalence
            }
        
        # Emerging variants
        emerging = self.detect_emerging_variants()
        
        return {
            'report': report,
            'variant_summary': variant_summary,
            'resistance_summary': resistance_summary,
            'emerging_variants': emerging
        }

    def run_full_analysis(self):
        """
        Run the complete analysis pipeline and store results
        """
        print(f"\n🧬 Starting Enhanced Genomics Surveillance System for {self.pathogen_type.replace('-', ' ').title()}")
        print("="*50)
        
        # Load data
        print("\n1. Loading enhanced genomic data...")
        self.load_sample_data()
        
        # Preprocess data
        print("\n2. Preprocessing data...")
        self.preprocess_data()
        
        # Perform variant clustering
        print("\n3. Performing enhanced variant clustering...")
        self.perform_variant_clustering()
        
        # Train ML models
        print("\n4. Training AI models...")
        self.train_variant_classifier()
        self.train_risk_predictor()
        
        # Train resistance predictor for bacteria
        if self.pathogen_type == 'antibiotic-resistant-bacteria':
            print("\n4a. Training antibiotic resistance predictor...")
            self.train_resistance_predictor()
        
        # Detect anomalies
        print("\n5. Detecting anomalous sequences...")
        self.detect_anomalies()
        
        # Detect emerging variants
        print("\n6. Detecting emerging variants...")
        self.detect_emerging_variants()
        
        # Generate report
        print("\n7. Generating enhanced surveillance report...")
        report_data = self.generate_surveillance_report()
        
        # Create dashboard
        print("\n8. Creating enhanced surveillance dashboard...")
        dashboard_fig = self.create_surveillance_dashboard()
        
        # Store results
        self.analysis_results = {
            'dashboard': dashboard_fig,
            'report': report_data,
            'data': self.data
        }
        
        print(f"\n🎯 Enhanced {self.pathogen_type.replace('-', ' ').title()} Surveillance Analysis Complete!")
        return self.analysis_results