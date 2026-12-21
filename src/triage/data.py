"""The labelled tickets and the help-centre articles. All of it is fictional.

The tickets were written and labelled by one person for a made-up shop, Lumen
Market. They include awkward cases on purpose: typos, two problems in one
ticket, greetings with no question, and mixed English and Spanish.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib import resources

CATEGORIES = ("account", "billing", "delivery", "other", "returns", "technical")
PRIORITIES = ("low", "normal", "urgent")
TEAMS = {
    "account": "Accounts & security",
    "billing": "Payments",
    "delivery": "Logistics",
    "returns": "Returns",
    "technical": "Web & app",
    "other": "General enquiries",
}


@dataclass(frozen=True)
class Ticket:
    text: str
    lang: str
    category: str
    priority: str


def load_tickets() -> list[Ticket]:
    with resources.files("triage").joinpath("data/tickets.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    tickets = [Ticket(r["text"], r["lang"], r["category"], r["priority"]) for r in rows]
    for ticket in tickets:
        if ticket.category not in CATEGORIES or ticket.priority not in PRIORITIES:
            raise ValueError(f"bad label in: {ticket.text[:40]}")
    return tickets


@dataclass(frozen=True)
class Article:
    id: str
    category: str
    lang: str
    title: str
    body: str


ARTICLES = [
    Article("KB-101", "billing", "en", "Double charges and charges you don't recognise",
            "If you see two charges for one order, the second is usually a card authorisation that disappears "
            "within 3 to 5 working days. If it has not gone after 5 days, or if you see a charge you did not make, "
            "reply with the last four digits of the card (never the full number) and we will investigate."),
    Article("KB-102", "billing", "en", "Invoices and receipts",
            "You can download an invoice for any order from Account > Orders. To add a company name or tax number, "
            "reply with both and we will reissue it within 2 working days."),
    Article("KB-103", "billing", "en", "Refund times",
            "Refunds go back to the original payment method. Banks take 5 to 10 working days to show them."),
    Article("KB-201", "delivery", "en", "Where is my order?",
            "Orders ship within 2 working days and arrive 2 to 5 days later. If tracking has not changed for 3 days, "
            "or it says delivered and nothing arrived, reply and we will open a claim with the courier."),
    Article("KB-202", "delivery", "en", "Changing the delivery address",
            "You can change the address until the order ships, from Account > Orders > Change address."),
    Article("KB-301", "returns", "en", "Returns and exchanges",
            "You have 30 days from delivery to return an item. Start the return from Account > Orders > Return; "
            "the label is free. Faulty or wrong items are replaced or refunded at no cost."),
    Article("KB-302", "returns", "en", "Product safety",
            "If a product is damaged, overheats or could hurt someone, stop using it straight away and unplug it. "
            "Do not return it by post: reply with a photo and we will arrange collection and a full refund."),
    Article("KB-401", "account", "en", "Can't sign in or think someone else has",
            "Reset your password from the sign-in page. If the email address on your account was changed without "
            "your permission, reply from the address you used before: we will lock the account and remove saved cards."),
    Article("KB-402", "account", "en", "Your data and account deletion",
            "You can ask for a copy of your data or for your account to be deleted. We confirm by email within 30 days."),
    Article("KB-501", "technical", "en", "Problems with the website or app",
            "Update the app, or try another browser with extensions turned off. If the problem continues, reply with "
            "your device, browser and a screenshot."),
    Article("KB-601", "other", "en", "Shops, wholesale and partnerships",
            "We sell online only. For orders over 100 units or partnership enquiries, write to the business team."),
    Article("KB-101-es", "billing", "es", "Cargos duplicados o que no reconoces",
            "Si ves dos cargos por un pedido, el segundo suele ser una autorización que desaparece en 3 a 5 días "
            "hábiles. Si no desaparece, o ves un cargo que no hiciste, responde con los cuatro últimos dígitos de la "
            "tarjeta (nunca el número completo) y lo investigaremos."),
    Article("KB-102-es", "billing", "es", "Facturas y recibos",
            "Puedes descargar la factura de cualquier pedido en Cuenta > Pedidos. Para añadir el nombre de la empresa "
            "o el CIF, respóndenos con ambos datos y la reemitiremos en 2 días hábiles."),
    Article("KB-103-es", "billing", "es", "Plazos de reembolso",
            "Los reembolsos vuelven al mismo medio de pago. Los bancos tardan de 5 a 10 días hábiles en mostrarlos."),
    Article("KB-201-es", "delivery", "es", "¿Dónde está mi pedido?",
            "Los pedidos salen en 2 días hábiles y llegan de 2 a 5 días después. Si el seguimiento no cambia en 3 días, "
            "o pone entregado y no ha llegado nada, respóndenos y abriremos una reclamación con la agencia."),
    Article("KB-301-es", "returns", "es", "Devoluciones y cambios",
            "Tienes 30 días desde la entrega para devolver un producto. Inicia la devolución en Cuenta > Pedidos > "
            "Devolver; la etiqueta es gratuita. Los productos defectuosos o equivocados se cambian o reembolsan sin coste."),
    Article("KB-302-es", "returns", "es", "Seguridad de los productos",
            "Si un producto está dañado, se calienta o puede hacer daño, deja de usarlo y desenchúfalo. No lo envíes por "
            "correo: respóndenos con una foto y organizaremos la recogida y el reembolso completo."),
    Article("KB-401-es", "account", "es", "No puedo entrar o creo que alguien ha entrado",
            "Restablece la contraseña desde la página de acceso. Si cambiaron el correo de tu cuenta sin tu permiso, "
            "escríbenos desde el correo anterior: bloquearemos la cuenta y borraremos las tarjetas guardadas."),
    Article("KB-501-es", "technical", "es", "Problemas con la web o la app",
            "Actualiza la app, o prueba otro navegador sin extensiones. Si sigue fallando, respóndenos con tu "
            "dispositivo, navegador y una captura de pantalla."),
    Article("KB-601-es", "other", "es", "Tiendas, venta al por mayor y colaboraciones",
            "Solo vendemos online. Para pedidos de más de 100 unidades o colaboraciones, escribe al equipo de empresas."),
]
