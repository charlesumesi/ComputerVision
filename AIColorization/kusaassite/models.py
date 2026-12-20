from django.db import models
import datetime

# Create your models here.

class Film(models.Model):
    title = models.CharField(max_length=100, default='Film Title', null=False)
    intro = models.TextField(default='Film Intro')
    title_f = models.CharField(max_length=150, default="Do not include any punctuation or spaces in title_f! (Instead, use underscores (Jo's becomes Jo_s ), unless fullstop where no underscore is used ('St. T' becomes 'St_T' and not 'St__T').)", null=False)
    file = models.FileField(upload_to='images/colorization', null=True)
    gif = models.FileField(upload_to='images/colorization', null=True) 
    still = models.FileField(upload_to='images/colorization', null=True)
    still_r = models.FileField(upload_to='images/colorization', null=True)
    timestamp = models.DateTimeField(default=datetime.datetime.now())
    def __str__(self):
        """Returns a human-readable string"""
        return self.title
    
class Record(models.Model):
    film_colorized = models.CharField(max_length=100, default='Film Title_f as given in Film.title_f', null=False)
    raw_start = models.CharField(max_length=10, default='', null=False)
    raw_end = models.CharField(max_length=10, default='', null=False)
    cleaned_start = models.CharField(max_length=10, default='', null=False)
    cleaned_end = models.CharField(max_length=10, default='', null=False)
    duration = models.CharField(max_length=10, default='', null=False)
    session_id = models.TextField(default='Session ID')
    timestamp = models.DateTimeField(default=datetime.datetime.now())

class Colorvisionissue(models.Model):
    title = models.TextField(default='Issue Title')
    issueno = models.CharField(max_length=50, default='', null=False)
    author = models.CharField(max_length=50, default='', null=False)
    shortintro = models.TextField(default='Issue Short Intro')
    introduction = models.TextField(default='Issue Introduction')
    main_para1 = models.TextField(default='First paragraph of Main for Issue')
    conclusion = models.TextField(default='Conclusion')
    reference1 = models.TextField(default='Reference 1', null=True)
    reference2 = models.TextField(default='Reference 2', null=True)
    reference3 = models.TextField(default='Reference 3', null=True)
    timestamp = models.DateTimeField(default=datetime.datetime.now())
    def __str__(self):
        """Returns a human-readable string"""
        return self.title

class Email(models.Model):
    forename = models.CharField(max_length=100, default='Forename', null=False)
    surname = models.CharField(max_length=100, default='Surname', null=False)
    email_address = models.CharField(max_length=100, default='Email Address', null=False)
    subject_title = models.CharField(max_length=100, default='Subject Title', null=False)
    message = models.TextField(default='Email Message')
    session_id = models.TextField(default='Session ID')
    timestamp = models.DateTimeField(default=datetime.datetime.now())
