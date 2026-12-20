from django.shortcuts import render, redirect
from django.db.models.query import EmptyQuerySet
from django.db.models import Q
from .models import *
from django.http import FileResponse
from django.http import Http404 

from .video import *
from .tasks import *
from .audvideo import *

import datetime
import requests


# Create your views here.

def index(request):
    """View for index.html"""
    films = Film.objects.all()
    colorvisionissues = Colorvisionissue.objects.all()
    context = {
        'films' : films,
        'colorvisionissues' : colorvisionissues,
    }
    return render(request, 'kusaassite/index.html', context)

def search(request):

    """View for search.html"""

    if request.method == 'POST':
        query = request.POST['query']
        film_query = Film.objects.filter(Q(title__icontains=query) | Q(intro__icontains=query))
        colorvisionissue_query = Colorvisionissue.objects.filter(Q(title__icontains=query) | Q(issueno__icontains=query) | Q(introduction__icontains=query) | Q(main_para1__icontains=query) | Q(conclusion__icontains=query) | Q(reference1__icontains=query) | Q(reference2__icontains=query) | Q(reference3__icontains=query))

        if query == ' ' or len(query) == 0:
            return redirect('index')
        elif 'about'.lower() in query.lower():
            return redirect('about')
        elif 'video'.lower() in query.lower():
            return redirect('videos')
        elif 'colorvision'.lower() in query.lower():
            return redirect('colorvisionhome')
        elif 'miscellaneous'.lower() in query.lower():
            return redirect('miscellaneous')
        else:
            context = {
                'query' : query,
                'film_query' : film_query,
                'colorvisionissue_query' : colorvisionissue_query,

            }
            return render(request, 'kusaassite/search.html', context)
        
def about(request):
    """View for about.html"""
    films = Film.objects.all()
    colorvisionissues = Colorvisionissue.objects.all()
    context = {
        'films' : films,
        'colorvisionissues' : colorvisionissues,
    }
    return render(request, 'kusaassite/navigation/about.html', context)
        
def videos(request):
    """View for videos.html"""
    films = Film.objects.order_by('title')
    colorvisionissues = Colorvisionissue.objects.all()
    context = {
        'films' : films,
        'colorvisionissues' : colorvisionissues,
    }
    return render(request, 'kusaassite/navigation/videos.html', context)

def colorvisionhome(request):
    """View for colorvisionhome.html"""
    colorvisionissues = Colorvisionissue.objects.order_by('timestamp')
    films = Film.objects.all()
    context = {
        'colorvisionissues' : colorvisionissues,
        'film' : films,
    }
    return render(request, 'kusaassite/navigation/colorvisionhome.html', context)
                    
def miscellaneous(request):
    """View for miscellaneous.html"""
    films = Film.objects.all()
    colorvisionissues = Colorvisionissue.objects.all()
    context = {
        'films' : films,
        'colorvisionissues' : colorvisionissues,
    }
    return render(request, 'kusaassite/navigation/miscellaneous.html', context)

def colorizationtitle(request, colorizationtitle_id):

    """View for colorizationtitle.html"""

    film = Film.objects.get(pk=colorizationtitle_id)
    colorvisionissues = Colorvisionissue.objects.all()

    context = {
        'film' : film,
        'colorvisionissues' : colorvisionissues,
    }
    return render(request, 'kusaassite/colorization/colorizationtitle.html', context)

def colorizationprogress(request):

    """View for colorizationprogress.html"""

    films = Film.objects.all()
    colorvisionissues = Colorvisionissue.objects.all()

    if request.method == 'POST':
        session_id = request.POST['session_id']
        if not request.session.session_key:
            request.session.save()
        session_id = request.session.session_key
        title_f = request.POST['title_f']
        start = request.POST['start']
        end = request.POST['end']

        task = colorize.delay(title_f, start, end, session_id)
        task_id = task.task_id

        context = {
            'films': films,
            'colorvisionissues' : colorvisionissues,
            'task_id' : task_id 
        }
        return render(request, 'kusaassite/colorization/colorizationprogress.html', context)
    
    else:
        return render(request, 'kusaassite/colorization/colorizationprogress.html')

def colorizeddownload(request):

    """Enables integration of available audio with colorized video and downloading of the video"""

    if request.method == 'POST':
        session_id = request.POST['collect_id']
        if not request.session.session_key:
            request.session.save()
        session_id = request.session.session_key
        record = Record.objects.latest('timestamp')

        if session_id == record.session_id:
            colorized = AudVideo(session_id)
            _, audio_status = colorized.integrate_aud()
            if audio_status == 'with_audio':
                return FileResponse(open('kusaassite/static/images/colorization/' + str(session_id) + '/' + str(session_id) + '_colorized_with_aud.mp4', 'rb'), 
                                    as_attachment=True)
            elif audio_status == 'no_audio':
                return FileResponse(open('kusaassite/static/images/colorization/' + str(session_id) + '/' + str(session_id) + '_colorized.mp4', 'rb'), 
                                    as_attachment=True)
            
# For update:
# django view function to send task to celery and come back to the same function when task is complete

        
def colorvisionissue(request, colorvisionissue_id):

    """View for colorvisionissue.html"""

    colorvisionissue = Colorvisionissue.objects.get(pk=colorvisionissue_id)
    films = Film.objects.all()

    context = {
        'colorvisionissue' : colorvisionissue,
        'films' : films,
    }
    return render(request, 'kusaassite/colorvision/colorvisionissue.html', context)

def contact(request):
    """View for contact.html"""
    films = Film.objects.all()
    colorvisionissues = Colorvisionissue.objects.all()
    context = {
        'films' : films,
        'colorvisionissues' : colorvisionissues,
    }
    return render(request, 'kusaassite/messagetricolvid/contact.html', context)

def acknowledged(request):

    """View for acknowledged.html"""

    films = Film.objects.all()
    colorvisionissues = Colorvisionissue.objects.all()

    if request.method == 'POST':
        forename = request.POST['forename']
        surname = request.POST['surname']
        email_address = request.POST['email_address']
        subject_title = request.POST['subject_title']
        message = request.POST['message']
        session_id = request.POST['session_id']
        if not request.session.session_key:
            request.session.save()
        session_id = request.session.session_key

        # Conditions to be met before sending message (includes 'white' and 'black' lists)
        if '@' not in email_address:
            return redirect('problems')
        
        else:
            save_message = Email(forename = forename, surname = surname, email_address = email_address, subject_title = subject_title, 
                                message = message, session_id = session_id,
                                timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            save_message.save()
            context = {
                'films' : films,
                'colorvisionissues' : colorvisionissues,
            }
            return render(request, 'kusaassite/messagetricolvid/acknowledged.html', context)
           
    else:
        return redirect('problems')

def problems(request):
    """View for problems.html"""
    films = Film.objects.all()
    colorvisionissues = Colorvisionissue.objects.all()
    context = {
        'films' : films,
        'colorvisionissues' : colorvisionissues,
    }
    return render(request, 'kusaassite/messagetricolvid/problems.html', context)

def notfound(request, param):

    """View for notfound.html"""

    films = Film.objects.all()
    colorvisionissues = Colorvisionissue.objects.all()

    if not param:
        raise Http404

    context = {
        'films' : films,
        'colorvisionissues' : colorvisionissues,
    }
    return render(request, 'kusaassite/messagetricolvid/notfound.html', context)

