from django import forms


class UploadForm(forms.Form):
    file = forms.FileField(
        label="Choose PDF",
        help_text="Removes PapaCambridge / Form stamp watermarks only. Exam questions stay.",
        widget=forms.ClearableFileInput(
            attrs={
                "accept": ".pdf,application/pdf",
                "id": "id_file",
            }
        ),
    )
