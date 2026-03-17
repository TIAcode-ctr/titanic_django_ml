import os
import sys
import django

# Ajout du chemin du projet pour que Python trouve 'titanic_app'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

# Configuration de l'environnement Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'titanic_project.settings')
django.setup()

# Import du modèle après la configuration de Django
try:
    from titanic_app.ml_model import TitanicModel
    print("Module titanic_app trouvé avec succès !")
except ImportError as e:
    print(f"Erreur d'importation : {e}")
    print("Vérifiez que le dossier 'titanic_app' contient bien un fichier __init__.py")
    sys.exit(1)

def run_training():
    print("--- Début de l'entraînement ---")
    
    if not os.path.exists('train.csv'):
        print("ERREUR : Le fichier 'train.csv' est absent de la racine !")
        return

    try:
        titanic = TitanicModel()
        titanic.train_models()
        print("--- ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS ---")
        print("Les fichiers .pkl ont été créés dans titanic_app/models/")
    except Exception as e:
        print(f"Erreur durant l'entraînement : {e}")

if __name__ == "__main__":
    run_training()