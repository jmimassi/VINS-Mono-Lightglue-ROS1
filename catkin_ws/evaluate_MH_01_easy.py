#!/usr/bin/env python3
"""
Script d'évaluation automatique post-MCVIO
Lance automatiquement après un run MCVIO pour :
1. Convertir les trajectoires au format TUM
2. Comparer avec ground truth via evo
3. Générer les plots de comparaison
4. Afficher la visualisation 3D alignée
5. Archiver les résultats avec timestamp
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import subprocess
import csv
import argparse
from pathlib import Path
import shutil
from datetime import datetime

DATASETS_JSON = "/workspaces/MCVIO-Docker/datasets.json"

def load_datasets_config():
    """Charge la config des datasets depuis datasets.json"""
    if os.path.exists(DATASETS_JSON):
        with open(DATASETS_JSON, 'r') as f:
            return json.load(f)
    return None

def get_current_dataset():
    """Retourne le dataset courant depuis datasets.json"""
    config = load_datasets_config()
    if config:
        return config.get("current", "MH_01_easy")
    return "MH_01_easy"

def find_groundtruth_file(dataset_name="MH_01_easy"):
    """Trouve le fichier ground truth pour la séquence donnée"""
    # D'abord chercher dans datasets.json
    config = load_datasets_config()
    if config and dataset_name in config.get("datasets", {}):
        gt_path = config["datasets"][dataset_name].get("groundtruth")
        if gt_path and os.path.exists(gt_path):
            return gt_path

    # Fallback: chemins possibles
    possible_paths = [
        f"/workspaces/dataset/{dataset_name}_fixed/mav0/state_groundtruth_estimate0/data.csv",
        f"/workspaces/dataset/{dataset_name}_inside_ground_truth/mav0/state_groundtruth_estimate0/data.csv",
        f"/workspaces/dataset/{dataset_name}/mav0/state_groundtruth_estimate0/data.csv",
        # EuRoC default location
        f"/workspaces/dataset/mav0/state_groundtruth_estimate0/data.csv",
        # ROVTIO dataset
        f"/workspaces/dataset/lt2/mav0/state_groundtruth_estimate0/data.csv",
    ]

    # Special case for ROVTIO
    if "rovtio" in dataset_name.lower() or "m100" in dataset_name.lower() or "charlie" in dataset_name.lower():
        rovtio_path = "/workspaces/dataset/lt2/mav0/state_groundtruth_estimate0/data.csv"
        if os.path.exists(rovtio_path):
            return rovtio_path

    for path in possible_paths:
        if os.path.exists(path):
            return path

    print(f"❌ Ground truth non trouvé pour {dataset_name}")
    print("Chemins recherchés:")
    for path in possible_paths:
        print(f"  - {path}")
    return None

def convert_mcvio_to_tum(csv_file, output_file):
    """Convertit le CSV MCVIO au format TUM"""
    print(f"🔄 Conversion MCVIO -> TUM: {csv_file} -> {output_file}")
    
    with open(csv_file, 'r') as infile, open(output_file, 'w') as outfile:
        reader = csv.reader(infile)
        for row in reader:
            if len(row) >= 8:  # Vérifier qu'on a assez de colonnes
                # MCVIO: timestamp, x, y, z, qw, qx, qy, qz, vx, vy, vz
                # TUM: timestamp x y z qx qy qz qw
                timestamp = float(row[0]) / 1e9  # ns -> s
                x, y, z = row[1], row[2], row[3]
                qw, qx, qy, qz = row[4], row[5], row[6], row[7]
                outfile.write(f"{timestamp} {x} {y} {z} {qx} {qy} {qz} {qw}\n")

def convert_euroc_gt_to_tum(csv_file, output_file):
    """Convertit le ground truth EuRoC au format TUM"""
    print(f"🔄 Conversion EuRoC GT -> TUM: {csv_file} -> {output_file}")
    
    with open(csv_file, 'r') as infile, open(output_file, 'w') as outfile:
        reader = csv.reader(infile)
        next(reader)  # Skip header
        for row in reader:
            if len(row) >= 8:
                # EuRoC: timestamp, x, y, z, qw, qx, qy, qz, ...
                # TUM: timestamp x y z qx qy qz qw
                timestamp = float(row[0]) / 1e9  # ns -> s
                x, y, z = row[1], row[2], row[3]
                qw, qx, qy, qz = row[4], row[5], row[6], row[7]
                outfile.write(f"{timestamp} {x} {y} {z} {qx} {qy} {qz} {qw}\n")

def run_evo_comparison(gt_file, est_file, output_dir):
    """Lance la comparaison evo et extrait les résultats"""
    print(f"🔄 Lancement evo APE...")
    
    # Remove old results file to avoid overwrite prompt
    results_file = os.path.join(output_dir, "results.zip")
    if os.path.exists(results_file):
        os.remove(results_file)

    cmd = [
        "evo_ape", "tum", gt_file, est_file,
        "-va", "--save_results", "results.zip"
    ]
    
    result = subprocess.run(cmd, cwd=output_dir, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"❌ Erreur evo: {result.stderr}")
        return False
        
    print("✅ Comparaison evo terminée")
    
    # Extraire les résultats
    subprocess.run(["unzip", "-o", "results.zip"], cwd=output_dir, capture_output=True)
    return True

def create_analysis_plots(output_dir):
    """Crée les plots d'analyse des erreurs"""
    print("🔄 Génération des plots d'analyse...")
    
    try:
        errors = np.load(os.path.join(output_dir, 'error_array.npy'))
        timestamps = np.load(os.path.join(output_dir, 'timestamps.npy'))
        distances = np.load(os.path.join(output_dir, 'distances_from_start.npy'))
        seconds = np.load(os.path.join(output_dir, 'seconds_from_start.npy'))
        
        # Create plots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Erreur vs temps
        ax1.plot(seconds, errors, 'b-', linewidth=1)
        ax1.set_xlabel('Temps (s)')
        ax1.set_ylabel('Erreur APE (m)')
        ax1.set_title('Erreur vs Temps')
        ax1.grid(True)
        ax1.axhline(y=np.mean(errors), color='r', linestyle='--', label=f'Moyenne: {np.mean(errors):.3f}m')
        ax1.legend()
        
        # 2. Erreur vs distance
        ax2.plot(distances, errors, 'g-', linewidth=1)
        ax2.set_xlabel('Distance (m)')
        ax2.set_ylabel('Erreur APE (m)')
        ax2.set_title('Erreur vs Distance')
        ax2.grid(True)
        ax2.axhline(y=np.mean(errors), color='r', linestyle='--', label=f'Moyenne: {np.mean(errors):.3f}m')
        ax2.legend()
        
        # 3. Histogramme
        ax3.hist(errors, bins=50, alpha=0.7, color='orange', edgecolor='black')
        ax3.set_xlabel('Erreur APE (m)')
        ax3.set_ylabel('Fréquence')
        ax3.set_title('Distribution des erreurs')
        ax3.axvline(x=np.mean(errors), color='r', linestyle='--', label=f'Moyenne: {np.mean(errors):.3f}m')
        ax3.axvline(x=np.median(errors), color='g', linestyle='--', label=f'Médiane: {np.median(errors):.3f}m')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Statistiques
        ax4.boxplot(errors, vert=True)
        ax4.set_ylabel('Erreur APE (m)')
        ax4.set_title('Box Plot des erreurs')
        ax4.grid(True, alpha=0.3)
        
        stats_text = f'''RMSE: {np.sqrt(np.mean(errors**2)):.3f} m
Moyenne: {np.mean(errors):.3f} m
Médiane: {np.median(errors):.3f} m
Std: {np.std(errors):.3f} m
Min: {np.min(errors):.3f} m
Max: {np.max(errors):.3f} m'''
        ax4.text(1.2, np.max(errors)*0.8, stats_text, fontsize=10,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'error_analysis.png'), dpi=150, bbox_inches='tight')
        print("✅ Plots d'analyse sauvegardés: error_analysis.png")
        
    except Exception as e:
        print(f"❌ Erreur création plots: {e}")

def create_3d_comparison(output_dir):
    """Crée la comparaison 3D avec alignement evo"""
    print("🔄 Génération de la comparaison 3D...")
    
    try:
        # Load data
        gt_data = np.loadtxt(os.path.join(output_dir, 'groundtruth.tum'))
        est_data = np.loadtxt(os.path.join(output_dir, 'trajectory.tum'))
        alignment = np.load(os.path.join(output_dir, 'alignment_transformation_sim3.npy'))
        errors = np.load(os.path.join(output_dir, 'error_array.npy'))
        timestamps_sync = np.load(os.path.join(output_dir, 'timestamps.npy'))
        
        # Find synchronized indices
        gt_indices = []
        est_indices = []
        for t in timestamps_sync:
            gt_idx = np.argmin(np.abs(gt_data[:, 0] - t))
            est_idx = np.argmin(np.abs(est_data[:, 0] - t))
            gt_indices.append(gt_idx)
            est_indices.append(est_idx)
        
        gt_pos_sync = gt_data[gt_indices, 1:4]
        est_pos_sync = est_data[est_indices, 1:4]
        
        # Apply evo alignment
        R_evo = alignment[:3, :3]
        t_evo = alignment[:3, 3]
        est_pos_aligned = (R_evo @ est_pos_sync.T).T + t_evo
        
        # Create 3D plot
        fig = plt.figure(figsize=(16, 8))
        
        # Raw trajectories
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.plot(gt_data[:, 1], gt_data[:, 2], gt_data[:, 3], 'g-', linewidth=2, label='Ground Truth', alpha=0.8)
        ax1.plot(est_data[:, 1], est_data[:, 2], est_data[:, 3], 'r-', linewidth=2, label='MCVIO (brut)', alpha=0.8)
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title('Trajectoires AVANT alignement')
        ax1.legend()
        ax1.grid(True)
        
        # Aligned trajectories
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.plot(gt_pos_sync[:, 0], gt_pos_sync[:, 1], gt_pos_sync[:, 2], 'g-', linewidth=2, label='Ground Truth', alpha=0.8)
        ax2.plot(est_pos_aligned[:, 0], est_pos_aligned[:, 1], est_pos_aligned[:, 2], 'r-', linewidth=2, label='MCVIO (aligné)', alpha=0.8)
        
        # Mark start points
        ax2.scatter(gt_pos_sync[0, 0], gt_pos_sync[0, 1], gt_pos_sync[0, 2], c='green', s=100, marker='o', label='Début')
        ax2.scatter(est_pos_aligned[0, 0], est_pos_aligned[0, 1], est_pos_aligned[0, 2], c='red', s=100, marker='o')
        
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_zlabel('Z (m)')
        ax2.set_title('Trajectoires APRÈS alignement EVO')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '3d_comparison.png'), dpi=150, bbox_inches='tight')
        print("✅ Comparaison 3D sauvegardée: 3d_comparison.png")
        
    except Exception as e:
        print(f"❌ Erreur création 3D: {e}")

def print_summary(output_dir):
    """Affiche le résumé des résultats"""
    try:
        import json
        with open(os.path.join(output_dir, 'stats.json'), 'r') as f:
            stats = json.load(f)
        
        print("\n" + "="*50)
        print("🎯 RÉSULTATS DE L'ÉVALUATION MCVIO")
        print("="*50)
        print(f"RMSE:     {stats['rmse']:.4f} m")
        print(f"Moyenne:  {stats['mean']:.4f} m")
        print(f"Médiane:  {stats['median']:.4f} m")
        print(f"Écart-type: {stats['std']:.4f} m")
        print(f"Min:      {stats['min']:.4f} m")
        print(f"Max:      {stats['max']:.4f} m")
        
        errors = np.load(os.path.join(output_dir, 'error_array.npy'))
        distances = np.load(os.path.join(output_dir, 'distances_from_start.npy'))
        seconds = np.load(os.path.join(output_dir, 'seconds_from_start.npy'))
        
        print(f"\nTrajectoire: {distances[-1]:.2f} m en {seconds[-1]:.2f} s")
        print(f"Erreurs < 0.5m: {np.sum(errors < 0.5)/len(errors)*100:.1f}%")
        print(f"Erreurs < 1.0m: {np.sum(errors < 1.0)/len(errors)*100:.1f}%")
        
        print("\n📁 Fichiers générés:")
        print(f"  - error_analysis.png  (Analyse des erreurs)")
        print(f"  - 3d_comparison.png   (Comparaison 3D)")
        print(f"  - results.zip         (Résultats evo)")
        print("="*50)
        
    except Exception as e:
        print(f"❌ Erreur affichage résumé: {e}")

def archive_results(results_dir):
    """Archive les résultats avec un timestamp pour libérer le dossier"""
    try:
        # Générer timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        parent_dir = os.path.dirname(results_dir)
        archive_name = f"mcvio_output_{timestamp}"
        archive_path = os.path.join(parent_dir, archive_name)
        
        print(f"\n📦 Archivage des résultats...")
        print(f"📂 {results_dir} -> {archive_path}")
        
        # Copier tout le contenu vers l'archive
        shutil.copytree(results_dir, archive_path)
        
        # Supprimer le dossier original (sauf les fichiers MCVIO de base)
        files_to_keep = ['vins_result_no_loop.csv']
        
        # Supprimer tous les fichiers sauf ceux à garder
        for item in os.listdir(results_dir):
            item_path = os.path.join(results_dir, item)
            if item not in files_to_keep:
                if os.path.isfile(item_path):
                    os.remove(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
        
        print(f"✅ Résultats archivés dans: {archive_name}")
        print(f"🧹 Dossier {results_dir} nettoyé et prêt pour la prochaine analyse")
        
    except Exception as e:
        print(f"⚠️  Erreur lors de l'archivage: {e}")
        print("Les résultats restent dans le dossier original")

def main():
    parser = argparse.ArgumentParser(description='Évaluation automatique post-MCVIO')
    parser.add_argument('--output-path', default='/workspaces/MCVIO-Docker/mcvio_output',
                       help='Chemin vers le dossier de sortie MCVIO')
    parser.add_argument('--dataset', default='MH_01_easy',
                       help='Nom de la séquence (ex: MH_01_easy). Si non spécifié, utilise datasets.json')
    parser.add_argument('--results-dir',
                       help='Dossier pour sauvegarder les résultats (défaut: même que output-path)')

    args = parser.parse_args()

    output_path = args.output_path
    # Utiliser le dataset courant de datasets.json si non spécifié
    dataset_name = args.dataset or get_current_dataset()
    results_dir = args.results_dir or output_path
    
    print(f"🚀 Début de l'évaluation MCVIO")
    print(f"📂 Dossier de sortie: {output_path}")
    print(f"📊 Dataset: {dataset_name}")
    print(f"💾 Résultats dans: {results_dir}")
    
    # Vérifier que le fichier MCVIO existe
    mcvio_csv = os.path.join(output_path, "vins_result_no_loop.csv")
    if not os.path.exists(mcvio_csv):
        print(f"❌ Fichier MCVIO non trouvé: {mcvio_csv}")
        print("Vérifiez que MCVIO a bien terminé son exécution.")
        return 1
    
    # Trouver le ground truth
    gt_csv = find_groundtruth_file(dataset_name)
    if not gt_csv:
        return 1
    
    # Créer le dossier de résultats
    os.makedirs(results_dir, exist_ok=True)
    
    # Convertir les trajectoires
    mcvio_tum = os.path.join(results_dir, "trajectory.tum")
    gt_tum = os.path.join(results_dir, "groundtruth.tum")
    
    convert_mcvio_to_tum(mcvio_csv, mcvio_tum)
    convert_euroc_gt_to_tum(gt_csv, gt_tum)
    
    # Lancer evo
    if not run_evo_comparison(gt_tum, mcvio_tum, results_dir):
        return 1
    
    # Générer les plots
    create_analysis_plots(results_dir)
    create_3d_comparison(results_dir)
    
    # Afficher le résumé
    print_summary(results_dir)
    
    # Archive les résultats avec timestamp
    archive_results(results_dir)
    
    print("✅ Évaluation terminée avec succès!")
    return 0

if __name__ == "__main__":
    sys.exit(main())