from typing import Optional

from fastapi.responses import HTMLResponse


def render_form(
    text: str = "",
    prediction: Optional[str] = None,
    confidence: Optional[float] = None,
    error: Optional[str] = None,
) -> HTMLResponse:
    body = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        "<meta charset='utf-8'/>",
        "<title>Sentiment Analyzer</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; margin: 2rem auto; max-width: 620px; }",
        ".container { padding: 1.5rem; border: 1px solid #ddd; border-radius: 8px; }",
        "textarea { width: 100%; min-height: 140px; font-size: 1rem; padding: 0.5rem; }",
        "button { padding: 0.6rem 1.2rem; font-size: 1rem; }",
        ".result { margin-top: 1rem; font-weight: bold; }",
        ".error { margin-top: 1rem; color: #b00020; }",
        "</style>",
        "</head>",
        "<body>",
        "<div class='container'>",
        "<h1>Natural-Language Sentiment Analyzer</h1>",
        "<form method='post' action='/predict-form'>",
        "<label for='text'>Enter text to analyze:</label><br/>",
        f"<textarea id='text' name='text' required>{text}</textarea><br/>",
        "<button type='submit'>Analyze</button>",
        "</form>",
    ]

    if prediction:
        conf_text = f" (confidence {confidence:.2%})" if confidence is not None else ""
        body.append(f"<p class='result'>Prediction: {prediction}{conf_text}</p>")

    if error:
        body.append(f"<p class='error'>{error}</p>")

    body.extend(
        [
            "<hr/>",
            "<p>Try the JSON API via <code>POST /predict</code> with payload "
            "<code>{\"text\": \"your review\"}</code>.</p>",
            "</div>",
            "</body>",
            "</html>",
        ]
    )

    return HTMLResponse(content="".join(body))
