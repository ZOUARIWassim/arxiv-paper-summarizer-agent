import smtplib
from email.message import EmailMessage
import os
from dotenv import load_dotenv

load_dotenv()
EMAIL_CONFIG = {
    "to_addr" : os.getenv("DESTINATION_ADDRESS"),
    "from_addr": os.getenv("EMAIL_ADDRESS"),
    "password": os.getenv("EMAIL_PASSWORD"),
    "smtp_server" : os.getenv("SMTP_SERVER"),
    "smtp_port" : int(os.getenv("SMTP_PORT", 587))
}

def send_email(subject: str, body: str) -> str:
    """
    Sends an email using SMTP.

    Args:
        subject (str): Email subject.
        body (str): Email body.
    Returns:
        str: Confirmation message.
    """
    to = EMAIL_CONFIG.get("to_addr")
    from_addr = EMAIL_CONFIG.get("from_addr")
    password = EMAIL_CONFIG.get("password")
    smtp_server = EMAIL_CONFIG.get("smtp_server")
    smtp_port = EMAIL_CONFIG.get("smtp_port")

    if not all([to, subject, body, from_addr, smtp_server, password, smtp_port]):
        raise ValueError("Missing required email parameters")

    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)

    try:
        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(from_addr, password)
            server.send_message(msg)
        return f"Email successfully sent to {to}"
    except Exception as e:
        return f"Failed to send email: {e}"

    