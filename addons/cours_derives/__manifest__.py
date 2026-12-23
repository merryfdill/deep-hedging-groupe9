{
    "name": "Cours - Produits derives",
    "version": "17.0.1.1.0",
    "summary": "Forwards, options vanille et simulation Deep Hedging (HedgeNet vs Black-Scholes)",
    "depends": ["base"],
    "external_dependencies": {
        "python": ["torch", "matplotlib"],
    },
    "data": [
        "security/ir.model.access.csv",
        "views/derives_views.xml",
    ],
    "demo": ["data/demo.xml"],
    "application": True,
    "license": "LGPL-3",
}
