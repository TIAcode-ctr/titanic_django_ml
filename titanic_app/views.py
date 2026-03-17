from django.shortcuts import render
from django.http import JsonResponse
from .ml_model import TitanicModel

# Initialisation du modèle
model = TitanicModel()

def home(request):
    return render(request, 'titanic_app/home.html')

def predict(request):
    if request.method == 'POST':
        try:
            # Récupération des données envoyées par le formulaire
            pclass = int(request.POST.get('pclass'))
            sex = request.POST.get('sex')
            age = float(request.POST.get('age'))
            fare = float(request.POST.get('fare'))

            # Chargement automatique des modèles si nécessaire
            if not model.models:
                model.load_models()

            # Prédiction
            predictions = model.predict(pclass, sex, age, fare)
            return JsonResponse({'success': True, 'predictions': predictions})
            
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)})
            
    return JsonResponse({'success': False, 'error': 'Invalid request'})