"""
URL configuration for kusaasproject project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/5.1/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path, include
from kusaassite import views
from django.conf import settings
from django.views.generic import RedirectView
from django.conf.urls.static import static

urlpatterns = [

    # path('admin/', admin.site.urls),
    path("", views.index, name="index"),
    path("search/", views.search, name="search"),
    path("search/", RedirectView.as_view(url="kusaassite/", permanent=True)),

    path("about/", views.about, name="about"),
    path("about/", RedirectView.as_view(url="kusaassite/", permanent=True)),
    path("videos/", views.videos, name="videos"),
    path("videos/", RedirectView.as_view(url="kusaassite/", permanent=True)),
    path("colorvisionhome/", views.colorvisionhome, name="colorvisionhome"),
    path("colorvisionhome/", RedirectView.as_view(url="kusaassite/", permanent=True)),
    path("miscellaneous/", views.miscellaneous, name="miscellaneous"),
    path("miscellaneous/", RedirectView.as_view(url="kusaassite/", permanent=True)),

    path("colorizationtitle/<colorizationtitle_id>/", views.colorizationtitle, name="colorizationtitle"),
    path("colorizationtitle/<colorizationtitle_id>/", RedirectView.as_view(url="kusaassite/", permanent=True)),
    path("colorizationprogress/", views.colorizationprogress, name="colorizationprogress"),
    path("colorizationprogress/", RedirectView.as_view(url="kusaassite/", permanent=True)),
    path("colorizeddownload/", views.colorizeddownload, name="colorizeddownload"),
    path("colorizeddownload/", RedirectView.as_view(url="kusaassite/", permanent=True)),

    path("colorvisionissue/<colorvisionissue_id>/", views.colorvisionissue, name="colorvisionissue"),
    path("colorvisionissue/<colorvisionissue_id>/", RedirectView.as_view(url="kusaassite/", permanent=True)),

    path('celery-progress/', include('celery_progress.urls')),
    path("contact/", views.contact, name="contact"),
    path("contact/", RedirectView.as_view(url="kusaassite/", permanent=True)),
    path("acknowledged/", views.acknowledged, name="acknowledged"),
    path("acknowledged/", RedirectView.as_view(url="kusaassite/", permanent=True)),
    path("problems/", views.problems, name="problems"),
    path("problems/", RedirectView.as_view(url="kusaassite/", permanent=True)),
    path("notfound/", views.notfound, name="notfound"),
    path("notfound/", RedirectView.as_view(url="kusaassite/", permanent=True)),

] + static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
