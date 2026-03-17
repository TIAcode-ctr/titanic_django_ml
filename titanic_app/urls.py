from django.urls import path
from . import views

urlpatterns = [
    # Quand l'utilisateur va sur l'accueil (''), on appelle la vue 'home'
    path('', views.home, name='home'),
    
    # Quand le formulaire envoie des données à '/predict/', on appelle la vue 'predict'
    path('predict/', views.predict, name='predict'),
]