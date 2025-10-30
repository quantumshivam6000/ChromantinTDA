# QUANTUM CHROMATIN TDA - H₀ FRAGMENTATION ANALYSIS
# Author: Shivam Chandra Verma


import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import MDS
from scipy.spatial.distance import pdist, squareform
import warnings
import gc

warnings.filterwarnings('ignore')

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# Import Ripser - REQUIRED
try:
    from ripser import ripser
except ImportError:
    print("ERROR: Ripser required. Install with: pip install ripser")
    raise

print("🧬 QUANTUM CHROMATIN TDA - H₀ ANALYSIS")
print("=" * 60)
print(f"   TDA Engine: Ripser")
print(f"   Random Seed: {RANDOM_SEED}")
print()


def normalize_hic_ice(contact_matrix, max_iter=100, tol=1e-5):
    """ICE normalization for Hi-C data"""
    M = contact_matrix.copy().astype(float)
    M[M <= 0] = 1e-6
    target = np.median(M.sum(axis=1))

    for _ in range(max_iter):
        row_sums = M.sum(axis=1)
        scale = np.where(row_sums == 0, 0, target / row_sums)
        M = (M.T * scale).T

        col_sums = M.sum(axis=0)
        scale_c = np.where(col_sums == 0, 0, target / col_sums)
        M = M * scale_c

        if np.max(np.abs(M.sum(axis=1) - target)) < tol:
            break

    return M


class OptimizedHiCLoader:
    """Generate biologically realistic Hi-C data with STRONGER cancer signatures"""

    def __init__(self, matrix_size=50, normalize=True):
        self.matrix_size = matrix_size
        self.normalize = normalize

    def generate_realistic_hic_data(self, cell_type="normal"):
        """Generate Hi-C matrix with enhanced cancer disruption"""

        print(f"🧮 Generating {self.matrix_size}×{self.matrix_size} {cell_type} matrix...")

        n = self.matrix_size
        contact_matrix = np.zeros((n, n))

        # Distance decay
        if cell_type == "normal":
            alpha = np.random.uniform(1.05, 1.15)
        else:
            alpha = np.random.uniform(0.85, 1.30)

        for i in range(n):
            for j in range(i, n):
                distance = abs(i - j)
                if distance == 0:
                    contact_freq = 100
                else:
                    contact_freq = 100 / (distance ** alpha)
                contact_matrix[i, j] = contact_matrix[j, i] = contact_freq

        # TAD structure
        if cell_type == "normal":
            n_tads = np.random.randint(3, 5)
            boundaries = np.linspace(0, n, n_tads + 1, dtype=int)
            tad_strength = np.random.uniform(3.5, 4.0)
        else:
            n_tads = np.random.randint(5, 8)
            boundaries = sorted([0] + list(np.random.choice(range(5, n - 5), n_tads - 1, replace=False)) + [n])
            tad_strength = np.random.uniform(2.0, 2.8)

        for k in range(len(boundaries) - 1):
            start, end = boundaries[k], boundaries[k + 1]
            contact_matrix[start:end, start:end] *= tad_strength

        # ENHANCED CANCER DISRUPTIONS
        if cell_type == "cancer":
            # A) Stronger chromosomal instability (35% instead of 25%)
            n_disruptions = int(n * 0.35)
            for _ in range(n_disruptions):
                region = np.random.randint(0, n)
                strength = np.random.uniform(0.2, 4.0)  # Stronger range
                start = max(0, region - 5)
                end = min(n, region + 5)
                contact_matrix[start:end, start:end] *= strength

            # B) Dramatic long-range contact loss
            long_range_mask = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) > 12
            contact_matrix[long_range_mask] *= np.random.uniform(0.2, 0.5)

            # C) TAD boundary erosion
            for k in range(len(boundaries) - 2):
                b1_end = boundaries[k + 1]
                b2_start = boundaries[k + 1]
                contact_matrix[b1_end - 3:b1_end + 3, b2_start - 3:b2_start + 3] *= 2.5

            # D) NEW: Mini-domains (fragmentation)
            n_mini_domains = np.random.randint(3, 6)
            for _ in range(n_mini_domains):
                center = np.random.randint(5, n - 5)
                size = np.random.randint(3, 7)
                start = max(0, center - size // 2)
                end = min(n, center + size // 2)
                contact_matrix[start:end, start:end] *= np.random.uniform(2.5, 4.5)

            # E) NEW: Matrix-wide noise (entropy increase)
            noise_mask = np.random.random((n, n)) < 0.15
            noise_values = np.random.uniform(0.3, 2.5, (n, n))
            contact_matrix[noise_mask] *= noise_values[noise_mask]

        # Experimental noise
        noise = np.random.exponential(0.1, (n, n))
        noise = (noise + noise.T) / 2
        contact_matrix += noise
        contact_matrix = np.maximum(contact_matrix, 0.1)

        if self.normalize:
            contact_matrix = normalize_hic_ice(contact_matrix)

        metadata = {
            'cell_type': cell_type,
            'n_tads': len(boundaries) - 1,
            'alpha': alpha,
            'tad_strength': tad_strength,
            'tad_boundaries': boundaries
        }

        return contact_matrix, metadata

    def generate_comprehensive_dataset(self, n_normal=40, n_cancer=40):
        """Generate full dataset"""
        print(f"📊 Creating dataset: {n_normal} normal + {n_cancer} cancer...")

        all_matrices, all_labels = [], []

        for _ in range(n_normal):
            matrix, _ = self.generate_realistic_hic_data("normal")
            all_matrices.append(matrix)
            all_labels.append(0)

        for _ in range(n_cancer):
            matrix, _ = self.generate_realistic_hic_data("cancer")
            all_matrices.append(matrix)
            all_labels.append(1)

        print("✅ Dataset complete!")
        return np.array(all_matrices), np.array(all_labels)


class Simple3DReconstructor:
    """Convert Hi-C to 3D coordinates with improved domain preservation"""

    def __init__(self, contact_matrix):
        self.contact_matrix = contact_matrix
        self.coords = None

    def build_3d_structure(self):
        """Enhanced 3D reconstruction"""
        print("🔄 Building 3D structure...")

        # Adaptive distance transformation
        distance_matrix = np.zeros_like(self.contact_matrix)
        contacts_flat = self.contact_matrix[self.contact_matrix > 0]

        if len(contacts_flat) > 0:
            strong_threshold = np.percentile(contacts_flat, 80)
            weak_threshold = np.percentile(contacts_flat, 20)
        else:
            strong_threshold = 1.0
            weak_threshold = 0.1

        for i in range(len(self.contact_matrix)):
            for j in range(len(self.contact_matrix)):
                if i == j:
                    distance_matrix[i, j] = 0
                else:
                    contact = self.contact_matrix[i, j]
                    if contact >= strong_threshold:
                        distance_matrix[i, j] = 0.5 / (contact + 1e-6)
                    elif contact <= weak_threshold:
                        distance_matrix[i, j] = 3.0 / np.sqrt(contact + 1e-6)
                    else:
                        distance_matrix[i, j] = 1.5 / (contact + 1e-6)

        distance_matrix = (distance_matrix + distance_matrix.T) / 2

        # MDS
        mds = MDS(n_components=3, dissimilarity='precomputed',
                  random_state=RANDOM_SEED, n_init=20, max_iter=2000, eps=1e-9)
        coords = mds.fit_transform(distance_matrix)

        # Scale
        coord_range = np.ptp(coords)
        if coord_range > 0:
            self.coords = coords * (5.0 / coord_range)
        else:
            self.coords = coords

        pairwise_dists = pdist(self.coords)
        print(f"   3D: min={np.min(pairwise_dists):.3f}, " +
              f"median={np.median(pairwise_dists):.3f}, max={np.max(pairwise_dists):.3f} μm")
        print("✅ 3D structure complete!")
        return self.coords

    def calculate_metrics(self):
        """Calculate 3D metrics"""
        if self.coords is None:
            self.build_3d_structure()

        center = np.mean(self.coords, axis=0)
        distances = np.linalg.norm(self.coords - center, axis=1)

        rg = np.sqrt(np.mean(distances ** 2))
        max_extent = np.max(distances)

        return {
            'radius_of_gyration': rg,
            'max_extent': max_extent,
            'compactness': rg / max_extent if max_extent > 0 else 0
        }


class ChromatinTDA:
    """H₀ Persistent Homology - Chromatin Domain Analysis"""

    def __init__(self, coords_3d):
        self.coords = coords_3d
        self.diagram_h0 = None
        self.features = {}

    def compute_h0_persistence(self):
        """Compute H₀ persistent homology"""
        print("🔍 Computing H₀ persistent homology...")

        pairwise_dists = pdist(self.coords)
        median_dist = np.median(pairwise_dists)
        max_dist = np.max(pairwise_dists)
        adaptive_thresh = min(max_dist * 0.7, 4.0)

        print(f"   Distance: median={median_dist:.3f}, max={max_dist:.3f}, thresh={adaptive_thresh:.3f} μm")

        result = ripser(self.coords, maxdim=0, thresh=adaptive_thresh, coeff=2)
        self.diagram_h0 = result['dgms'][0]

        h0_finite = self.diagram_h0[np.isfinite(self.diagram_h0[:, 1])]
        h0_count = len(h0_finite)

        print(f"   ✅ {h0_count} chromatin domains detected")

        if h0_count > 0:
            h0_pers = h0_finite[:, 1] - h0_finite[:, 0]
            print(f"      Persistence: mean={np.mean(h0_pers):.4f}, std={np.std(h0_pers):.4f}")

        return self.diagram_h0

    def extract_h0_features(self):
        """Extract H₀ features for ML"""
        if self.diagram_h0 is None:
            raise RuntimeError("Compute H₀ persistence first!")

        h0_finite = self.diagram_h0[np.isfinite(self.diagram_h0[:, 1])]

        if len(h0_finite) == 0:
            return {f'h0_{key}': 0 for key in ['count', 'mean_pers', 'std_pers',
                                               'median_pers', 'max_pers', 'min_pers', 'total_pers',
                                               'range_pers', 'entropy', 'mean_birth', 'std_birth',
                                               'mean_death', 'std_death', '25percentile_pers',
                                               '75percentile_pers', 'iqr_pers', 'cv_pers']}

        h0_pers = h0_finite[:, 1] - h0_finite[:, 0]
        h0_births = h0_finite[:, 0]
        h0_deaths = h0_finite[:, 1]

        features = {
            'h0_count': len(h0_pers),
            'h0_mean_pers': np.mean(h0_pers),
            'h0_std_pers': np.std(h0_pers),
            'h0_median_pers': np.median(h0_pers),
            'h0_max_pers': np.max(h0_pers),
            'h0_min_pers': np.min(h0_pers),
            'h0_total_pers': np.sum(h0_pers),
            'h0_range_pers': np.max(h0_pers) - np.min(h0_pers),
        }

        # Entropy
        h0_norm = h0_pers / np.sum(h0_pers) if np.sum(h0_pers) > 0 else h0_pers
        features['h0_entropy'] = -np.sum(h0_norm * np.log(h0_norm + 1e-10))

        # Birth/death stats
        features['h0_mean_birth'] = np.mean(h0_births)
        features['h0_std_birth'] = np.std(h0_births)
        features['h0_mean_death'] = np.mean(h0_deaths)
        features['h0_std_death'] = np.std(h0_deaths)

        # Percentiles
        features['h0_25percentile_pers'] = np.percentile(h0_pers, 25)
        features['h0_75percentile_pers'] = np.percentile(h0_pers, 75)
        features['h0_iqr_pers'] = features['h0_75percentile_pers'] - features['h0_25percentile_pers']

        # Coefficient of variation
        features['h0_cv_pers'] = features['h0_std_pers'] / features['h0_mean_pers'] if features[
                                                                                           'h0_mean_pers'] > 0 else 0

        self.features = features

        print(f"      ✓ {len(features)} H₀ features extracted")

        return self.features


class CancerDiagnosticSystem:
    """ML classifier using H₀ features"""

    def __init__(self):
        self.loader = OptimizedHiCLoader(normalize=True)
        self.classifier = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.results = {}

    def extract_all_features(self, contact_matrix):
        """Extract all features"""
        features = {}

        # Hi-C stats
        features['mean_contact'] = np.mean(contact_matrix)
        features['std_contact'] = np.std(contact_matrix)
        features['max_contact'] = np.max(contact_matrix)

        # Distance decay
        n = len(contact_matrix)
        decay_vals = [np.mean(np.diag(contact_matrix, k=d)) for d in range(1, min(15, n))]

        if len(decay_vals) > 2:
            log_decay = np.log(np.array(decay_vals) + 1e-6)
            log_dist = np.log(np.arange(1, len(decay_vals) + 1))
            features['decay_slope'] = np.polyfit(log_dist, log_decay, 1)[0]
            features['decay_r2'] = np.corrcoef(log_dist, log_decay)[0, 1] ** 2
        else:
            features['decay_slope'], features['decay_r2'] = 0, 0

        # 3D structure
        try:
            recon = Simple3DReconstructor(contact_matrix)
            coords = recon.build_3d_structure()
            metrics = recon.calculate_metrics()

            features['rg'] = metrics['radius_of_gyration']
            features['compactness'] = metrics['compactness']
        except:
            features['rg'], features['compactness'] = 0, 0
            coords = None

        # H₀ Topology
        if coords is not None:
            try:
                tda = ChromatinTDA(coords)
                tda.compute_h0_persistence()
                topo_features = tda.extract_h0_features()
                features.update(topo_features)
            except Exception as e:
                print(f"      H₀ TDA failed: {e}")
                for key in ['count', 'mean_pers', 'std_pers', 'median_pers', 'max_pers',
                            'min_pers', 'total_pers', 'range_pers', 'entropy',
                            'mean_birth', 'std_birth', 'mean_death', 'std_death',
                            '25percentile_pers', '75percentile_pers', 'iqr_pers', 'cv_pers']:
                    features[f'h0_{key}'] = 0
        else:
            for key in ['count', 'mean_pers', 'std_pers', 'median_pers', 'max_pers',
                        'min_pers', 'total_pers', 'range_pers', 'entropy',
                        'mean_birth', 'std_birth', 'mean_death', 'std_death',
                        '25percentile_pers', '75percentile_pers', 'iqr_pers', 'cv_pers']:
                features[f'h0_{key}'] = 0

        return features

    def prepare_data(self, n_samples=80):
        """Prepare dataset"""
        print(f"🔬 Preparing {n_samples} samples...")

        matrices, labels = self.loader.generate_comprehensive_dataset(
            n_normal=n_samples // 2, n_cancer=n_samples // 2)

        all_features = []
        for i, matrix in enumerate(matrices):
            print(f"   Sample {i + 1}/{len(matrices)}", end='\r')
            feats = self.extract_all_features(matrix)
            all_features.append(feats)

            if i % 10 == 0:
                gc.collect()

        print("\n✅ Feature extraction done!")

        df = pd.DataFrame(all_features).fillna(0)
        self.feature_names = list(df.columns)

        return df.values, labels

    def train(self, X, y):
        """Train classifier"""
        print("🤖 Training classifier...")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=RANDOM_SEED, stratify=y)

        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        self.classifier = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=RANDOM_SEED, class_weight='balanced')
        self.classifier.fit(X_train, y_train)

        test_pred = self.classifier.predict(X_test)
        test_proba = self.classifier.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, test_pred)
        auc = roc_auc_score(y_test, test_proba)
        cv_scores = cross_val_score(self.classifier, X_train, y_train, cv=5, scoring='roc_auc')

        self.results = {
            'test_accuracy': accuracy,
            'auc': auc,
            'cv_mean': np.mean(cv_scores),
            'cv_std': np.std(cv_scores),
            'feature_importance': self.classifier.feature_importances_,
            'y_test': y_test,
            'test_proba': test_proba
        }

        print(f"✅ Accuracy: {accuracy:.1%}, AUC: {auc:.3f}, CV: {np.mean(cv_scores):.3f}±{np.std(cv_scores):.3f}")
        return self.results

    def show_top_features(self, n=10):
        """Show top biomarkers"""
        importance = self.results['feature_importance']
        indices = np.argsort(importance)[::-1][:n]

        print(f"\n🏆 TOP {n} BIOMARKERS:")
        print("=" * 60)
        for i, idx in enumerate(indices, 1):
            print(f"{i:2d}. {self.feature_names[idx]:<30s} {importance[idx]:.4f}")


def run_complete_demo():
    """Run complete analysis"""

    print("\n" + "=" * 70)
    print("CHROMATIN H₀ TDA CANCER DETECTION")
    print("=" * 70 + "\n")

    # Generate samples
    loader = OptimizedHiCLoader(matrix_size=50, normalize=True)
    normal_mat, normal_meta = loader.generate_realistic_hic_data("normal")
    cancer_mat, cancer_meta = loader.generate_realistic_hic_data("cancer")

    print(f"\nPHASE 1: Hi-C Generated")
    print(f"  Normal: {normal_meta['n_tads']} TADs, α={normal_meta['alpha']:.2f}")
    print(f"  Cancer: {cancer_meta['n_tads']} TADs, α={cancer_meta['alpha']:.2f}")

    # 3D reconstruction
    print(f"\nPHASE 2: 3D Reconstruction")
    recon_n = Simple3DReconstructor(normal_mat)
    recon_c = Simple3DReconstructor(cancer_mat)
    coords_n = recon_n.build_3d_structure()
    coords_c = recon_c.build_3d_structure()
    metrics_n = recon_n.calculate_metrics()
    metrics_c = recon_c.calculate_metrics()
    print(f"  Normal RG: {metrics_n['radius_of_gyration']:.2f} μm")
    print(f"  Cancer RG: {metrics_c['radius_of_gyration']:.2f} μm")

    # H₀ TDA
    print(f"\nPHASE 3: H₀ Topological Analysis")
    tda_n = ChromatinTDA(coords_n)
    tda_c = ChromatinTDA(coords_c)
    tda_n.compute_h0_persistence()
    tda_c.compute_h0_persistence()
    feats_n = tda_n.extract_h0_features()
    feats_c = tda_c.extract_h0_features()
    print(f"  Normal: {feats_n['h0_count']} domains, entropy={feats_n['h0_entropy']:.3f}")
    print(f"  Cancer: {feats_c['h0_count']} domains, entropy={feats_c['h0_entropy']:.3f}")

    # Visualize H₀
    print(f"\n📊 Generating H₀ comparison...")
    visualize_h0_comparison(tda_n, tda_c)

    # ML
    print(f"\nPHASE 4: Machine Learning")
    system = CancerDiagnosticSystem()
    X, y = system.prepare_data(n_samples=80)
    results = system.train(X, y)
    system.show_top_features(10)

    print(f"\n{'=' * 70}")
    print("H₀ ANALYSIS SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Accuracy: {results['test_accuracy']:.1%}")
    print(f"  AUC: {results['auc']:.3f}")
    print(f"  Normal entropy: {feats_n['h0_entropy']:.3f}")
    print(f"  Cancer entropy: {feats_c['h0_entropy']:.3f}")
    print(f"  Entropy increase: {(feats_c['h0_entropy'] - feats_n['h0_entropy']) / feats_n['h0_entropy'] * 100:.1f}%")
    print(f"{'=' * 70}\n")

    return {
        'normal_meta': normal_meta,
        'cancer_meta': cancer_meta,
        'normal_metrics': metrics_n,
        'cancer_metrics': metrics_c,
        'normal_topo': feats_n,
        'cancer_topo': feats_c,
        'normal_tda': tda_n,
        'cancer_tda': tda_c,
        'ml_results': results,
        'diagnostic_system': system
    }


def visualize_h0_comparison(normal_tda, cancer_tda):
    """Three separate clean H₀ visualizations"""
    h0_n = normal_tda.diagram_h0[np.isfinite(normal_tda.diagram_h0[:, 1])]
    h0_c = cancer_tda.diagram_h0[np.isfinite(cancer_tda.diagram_h0[:, 1])]

    h0_n_pers = h0_n[:, 1] - h0_n[:, 0] if len(h0_n) > 0 else np.array([])
    h0_c_pers = h0_c[:, 1] - h0_c[:, 0] if len(h0_c) > 0 else np.array([])

    # FIGURE 1: Persistence Diagrams
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    if len(h0_n) > 0:
        vmax = max(np.max(h0_n_pers), np.max(h0_c_pers)) if len(h0_c_pers) > 0 else np.max(h0_n_pers)
        scatter = ax1.scatter(h0_n[:, 0], h0_n[:, 1], c=h0_n_pers, cmap='Blues',
                              s=100, alpha=0.7, edgecolors='darkblue', linewidths=1.5, vmin=0, vmax=vmax)
        max_val = max(np.max(h0_n[:, 0]), np.max(h0_n[:, 1])) * 1.05
        ax1.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=2.5)
        ax1.set_xlim(0, max_val)
        ax1.set_ylim(0, max_val)
        plt.colorbar(scatter, ax=ax1, fraction=0.046, pad=0.04).set_label('Persistence (μm)', fontsize=12,
                                                                          fontweight='bold')

        stats_text = f'Mean: {np.mean(h0_n_pers):.3f} μm\nStd: {np.std(h0_n_pers):.3f}\nMedian: {np.median(h0_n_pers):.3f}'
        ax1.text(0.03, 0.97, stats_text, transform=ax1.transAxes, fontsize=11, verticalalignment='top',
                 family='monospace', bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue',
                                               edgecolor='darkblue', linewidth=2, alpha=0.9))

    ax1.set_title(f'Normal: {len(h0_n)} Chromatin Domains', fontsize=15, fontweight='bold', color='darkblue', pad=15)
    ax1.set_xlabel('Birth (μm)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Death (μm)', fontsize=13, fontweight='bold')
    ax1.grid(alpha=0.3, linestyle='--', linewidth=0.8)
    ax1.set_facecolor('#f0f8ff')

    if len(h0_c) > 0:
        vmax = max(np.max(h0_n_pers) if len(h0_n_pers) > 0 else 0, np.max(h0_c_pers))
        scatter = ax2.scatter(h0_c[:, 0], h0_c[:, 1], c=h0_c_pers, cmap='Reds',
                              s=100, alpha=0.7, edgecolors='darkred', linewidths=1.5, vmin=0, vmax=vmax)
        max_val = max(np.max(h0_c[:, 0]), np.max(h0_c[:, 1])) * 1.05
        ax2.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=2.5)
        ax2.set_xlim(0, max_val)
        ax2.set_ylim(0, max_val)
        plt.colorbar(scatter, ax=ax2, fraction=0.046, pad=0.04).set_label('Persistence (μm)', fontsize=12,
                                                                          fontweight='bold')

        stats_text = f'Mean: {np.mean(h0_c_pers):.3f} μm\nStd: {np.std(h0_c_pers):.3f}\nMedian: {np.median(h0_c_pers):.3f}'
        ax2.text(0.03, 0.97, stats_text, transform=ax2.transAxes, fontsize=11, verticalalignment='top',
                 family='monospace', bbox=dict(boxstyle='round,pad=0.5', facecolor='mistyrose',
                                               edgecolor='darkred', linewidth=2, alpha=0.9))

    ax2.set_title(f'Cancer: {len(h0_c)} Chromatin Domains', fontsize=15, fontweight='bold', color='darkred', pad=15)
    ax2.set_xlabel('Birth (μm)', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Death (μm)', fontsize=13, fontweight='bold')
    ax2.grid(alpha=0.3, linestyle='--', linewidth=0.8)
    ax2.set_facecolor('#fff0f0')

    fig1.suptitle('H₀ Persistence Diagrams: Normal vs Cancer', fontsize=17, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.show()

    # FIGURE 2: Persistence Distribution
    fig2, ax3 = plt.subplots(figsize=(12, 6))

    if len(h0_n_pers) > 0 and len(h0_c_pers) > 0:
        bins = np.linspace(0, max(np.max(h0_n_pers), np.max(h0_c_pers)), 35)
        ax3.hist(h0_n_pers, bins=bins, alpha=0.6, color='blue', label=f'Normal (n={len(h0_n_pers)})',
                 edgecolor='darkblue', linewidth=1.5)
        ax3.hist(h0_c_pers, bins=bins, alpha=0.6, color='red', label=f'Cancer (n={len(h0_c_pers)})',
                 edgecolor='darkred', linewidth=1.5)
        ax3.axvline(np.mean(h0_n_pers), color='darkblue', linestyle='--', linewidth=3,
                    label=f'Normal Mean: {np.mean(h0_n_pers):.3f} μm')
        ax3.axvline(np.mean(h0_c_pers), color='darkred', linestyle='--', linewidth=3,
                    label=f'Cancer Mean: {np.mean(h0_c_pers):.3f} μm')

    ax3.set_xlabel('Persistence (μm)', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Frequency', fontsize=14, fontweight='bold')
    ax3.set_title('H₀ Persistence Distribution: Chromatin Domain Stability', fontsize=16, fontweight='bold', pad=15)
    ax3.legend(fontsize=12, framealpha=0.95, loc='upper right')
    ax3.grid(alpha=0.3, axis='y', linestyle='--')
    ax3.set_facecolor('#fafafa')

    plt.tight_layout()
    plt.show()

    # FIGURE 3: Quantitative Comparison
    fig3, ax4 = plt.subplots(figsize=(14, 6))

    if len(h0_n_pers) > 0 and len(h0_c_pers) > 0:
        h0_n_norm = h0_n_pers / np.sum(h0_n_pers)
        h0_c_norm = h0_c_pers / np.sum(h0_c_pers)
        entropy_n = -np.sum(h0_n_norm * np.log(h0_n_norm + 1e-10))
        entropy_c = -np.sum(h0_c_norm * np.log(h0_c_norm + 1e-10))

        stats_names = ['Domain\nCount', 'Mean\nPersistence', 'Std Dev\nPersistence',
                       'Median\nPersistence', 'Max\nPersistence', 'Entropy']
        normal_stats = [len(h0_n_pers), np.mean(h0_n_pers), np.std(h0_n_pers),
                        np.median(h0_n_pers), np.max(h0_n_pers), entropy_n]
        cancer_stats = [len(h0_c_pers), np.mean(h0_c_pers), np.std(h0_c_pers),
                        np.median(h0_c_pers), np.max(h0_c_pers), entropy_c]

        x = np.arange(len(stats_names))
        width = 0.38

        bars1 = ax4.bar(x - width / 2, normal_stats, width, label='Normal Chromatin', color='#4169E1',
                        alpha=0.8, edgecolor='darkblue', linewidth=2)
        bars2 = ax4.bar(x + width / 2, cancer_stats, width, label='Cancer Chromatin', color='#DC143C',
                        alpha=0.8, edgecolor='darkred', linewidth=2)

        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width() / 2., height * 1.02, f'{height:.2f}',
                         ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax4.set_xlabel('H₀ Topological Metric', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Value', fontsize=14, fontweight='bold')
        ax4.set_title('H₀ Quantitative Comparison: Chromatin Fragmentation Analysis',
                      fontsize=16, fontweight='bold', pad=15)
        ax4.set_xticks(x)
        ax4.set_xticklabels(stats_names, fontsize=11, fontweight='bold')
        ax4.legend(fontsize=13, framealpha=0.95, loc='upper left')
        ax4.grid(alpha=0.3, axis='y', linestyle='--')
        ax4.set_facecolor('#fafafa')

        # Add interpretation box
        interp_text = f'KEY FINDING: Cancer shows {((entropy_c - entropy_n) / entropy_n * 100):.1f}% entropy change'
        ax4.text(0.5, -0.15, interp_text, ha='center', transform=ax4.transAxes, fontsize=12,
                 style='italic', bbox=dict(boxstyle='round,pad=0.8', facecolor='wheat',
                                           edgecolor='orange', linewidth=2, alpha=0.85))

    plt.tight_layout()
    plt.show()


def visualize_hic_comparison(normal_mat, cancer_mat, normal_meta, cancer_meta):
    """Visualize Hi-C matrices"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    log_normal = np.log10(normal_mat + 1)
    im1 = axes[0].imshow(log_normal, cmap='Reds', origin='lower')

    if 'tad_boundaries' in normal_meta:
        for b in normal_meta['tad_boundaries'][1:-1]:
            axes[0].axhline(y=b, color='blue', linestyle='--', linewidth=2, alpha=0.7)
            axes[0].axvline(x=b, color='blue', linestyle='--', linewidth=2, alpha=0.7)

    axes[0].set_title(f"Normal\n{normal_meta['n_tads']} TADs, α={normal_meta['alpha']:.2f}",
                      fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Genomic Bin')
    axes[0].set_ylabel('Genomic Bin')
    plt.colorbar(im1, ax=axes[0], fraction=0.046)

    log_cancer = np.log10(cancer_mat + 1)
    im2 = axes[1].imshow(log_cancer, cmap='Reds', origin='lower')

    if 'tad_boundaries' in cancer_meta:
        for b in cancer_meta['tad_boundaries'][1:-1]:
            axes[1].axhline(y=b, color='green', linestyle='--', linewidth=2, alpha=0.7)
            axes[1].axvline(x=b, color='green', linestyle='--', linewidth=2, alpha=0.7)

    axes[1].set_title(f"Cancer\n{cancer_meta['n_tads']} TADs, α={cancer_meta['alpha']:.2f}",
                      fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Genomic Bin')
    axes[1].set_ylabel('Genomic Bin')
    plt.colorbar(im2, ax=axes[1], fraction=0.046)

    plt.suptitle('Hi-C Contact Matrices', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.show()


def visualize_ml_performance(results, feature_names):
    """Visualize ML performance"""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # ROC Curve
    fpr, tpr, _ = roc_curve(results['y_test'], results['test_proba'])
    axes[0].plot(fpr, tpr, 'b-', linewidth=5, label=f"H₀ TDA (AUC = {results['auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=3, label='Random')
    axes[0].fill_between(fpr, tpr, alpha=0.3, color='blue')
    axes[0].set_xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    axes[0].set_title('ROC Curve', fontsize=15, fontweight='bold')
    axes[0].legend(fontsize=12, loc='lower right')
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1])

    # Feature Importance
    importance = results['feature_importance']
    top_indices = np.argsort(importance)[::-1][:15]

    colors = ['#8B00FF' if 'h0_' in feature_names[i] else '#4682B4' for i in top_indices]

    y_pos = np.arange(len(top_indices))
    axes[1].barh(y_pos, importance[top_indices], color=colors, edgecolor='black', alpha=0.85, linewidth=1.5)

    display_names = []
    for i in top_indices:
        name = feature_names[i].replace('h0_', 'H₀: ').replace('_', ' ').title()
        display_names.append(name)

    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(display_names, fontsize=10)
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Importance', fontsize=14, fontweight='bold')
    axes[1].set_title('Top 15 Biomarkers', fontsize=15, fontweight='bold')
    axes[1].grid(alpha=0.3, axis='x')

    from matplotlib.patches import Patch
    h0_count = sum(1 for i in top_indices if 'h0_' in feature_names[i])
    legend_elements = [
        Patch(facecolor='#8B00FF', edgecolor='black', label=f'H₀ Features (n={h0_count})'),
        Patch(facecolor='#4682B4', edgecolor='black', label=f'Traditional (n={len(top_indices) - h0_count})')
    ]
    axes[1].legend(handles=legend_elements, loc='lower right', fontsize=10)

    axes[1].text(0.02, 0.98, f'H₀: {h0_count}/15', transform=axes[1].transAxes,
                 fontsize=11, verticalalignment='top', fontweight='bold',
                 bbox=dict(boxstyle='round', facecolor='plum', alpha=0.8))

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("\n🧬 Chromatin H₀ TDA Cancer Detection\n")
    results = run_complete_demo()

    print("\n📊 Generating additional visualizations...\n")

    # Hi-C matrices
    loader = OptimizedHiCLoader(matrix_size=50, normalize=True)
    normal_mat, normal_meta = loader.generate_realistic_hic_data("normal")
    print("READY FOR THESIS!")
    print("=" * 70)
    cancer_mat, cancer_meta = loader.generate_realistic_hic_data("cancer")
    visualize_hic_comparison(normal_mat, cancer_mat, normal_meta, cancer_meta)

    # ML performance
    visualize_ml_performance(results['ml_results'], results['diagnostic_system'].feature_names)

    print("\n✅ All visualizations complete!")
    print("\n" + "=" * 70)