from django.urls import path
from . import views

urlpatterns = [
    path('',                 views.index,           name='index'),
    path('predict/',         views.predict,         name='predict'),
    path('load-model/',      views.load_model,      name='load_model'),
    path('configure-model/', views.configure_model, name='configure_model'),
]
