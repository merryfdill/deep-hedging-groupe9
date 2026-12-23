FROM odoo:17

USER root

# Installation automatique de PyTorch (CPU) et Matplotlib pour l'inférence Deep Hedging
RUN pip install --no-cache-dir \
        torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir matplotlib

# Évite les erreurs/avertissements de cache Matplotlib avec l'utilisateur odoo
ENV MPLCONFIGDIR=/tmp/matplotlib

USER odoo
