from django.urls import path

from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("download/<str:filename>/", views.download, name="download"),
    path("view/<str:filename>/", views.view_file, name="view_file"),
    path("extract/<str:filename>/", views.extract, name="extract"),
    path("extracted/<str:job>/", views.extracted, name="extracted"),
    path("extracted/<str:job>/<path:path>", views.extracted_file, name="extracted_file"),
]
