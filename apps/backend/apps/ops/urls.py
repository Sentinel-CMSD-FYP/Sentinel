from django.urls import path, re_path

from . import consumers, views

S = "sites/<str:site_id>"

urlpatterns = [
    path("auth/login", views.login),
    path("auth/refresh", views.refresh),
    path("auth/logout", views.logout),
    path("auth/me", views.me),
    path("sites", views.sites),
    path(f"{S}", views.site_detail),
    path(f"{S}/state", views.site_state),
    path(f"{S}/plan", views.site_plan),
    path(f"{S}/grid", views.grid),
    path(f"{S}/zones", views.zones),
    path(f"{S}/zones/history", views.zone_history),
    path(f"{S}/zones/<str:zone_id>", views.zone_detail),
    path(f"{S}/cells/<str:cell_id>/attributes", views.cell_attributes),
    path(f"{S}/setup/proposals", views.proposals),
    path(f"{S}/setup/proposals/<str:proposal_id>/<str:decision>", views.resolve_proposal),
    path(f"{S}/exits", views.exits),
    path(f"{S}/thresholds", views.thresholds),
    path(f"{S}/risk-model", views.risk_model),
    path(f"{S}/drones", views.drones),
    path(f"{S}/replay", views.replay),
    path(f"{S}/analytics", views.analytics),
    path("cells/<str:cell_id>/history", views.cell_history),
    path("drones/<str:drone_id>", views.drone_detail),
    path("drones/<str:drone_id>/assignment", views.drone_assignment),
    path("drones/<str:drone_id>/source", views.drone_source),
    path("footage", views.footage),
    path("footage/<str:clip_id>/video", views.footage_video),
    path("alerts", views.alerts),
    path("alerts/<str:alert_id>", views.alert_detail),
    path("alerts/<str:alert_id>/acknowledge", views.acknowledge),
    path("alerts/<str:alert_id>/suggestions", views.alert_suggestions),
    path("suggestions", views.suggestions),
    path("suggestions/<str:suggestion_id>", views.suggestion_detail),
    path("suggestions/<str:suggestion_id>/outcome", views.outcome),
    re_path(r"^suggestions/(?P<suggestion_id>[^/]+)/(?P<decision>confirm|dismiss)$",
            views.decide),
    path("history/events", views.history),
    path("health", views.health),
    path("users", views.users),
    path("users/<str:user_id>", views.user_detail),
    path("roles", views.roles),
    path("audit-log", views.audit_log),
]

websocket_urlpatterns = [
    re_path(r"^ws/v1/sites/(?P<site_id>[^/]+)/live/?$", consumers.LiveConsumer.as_asgi()),
]
