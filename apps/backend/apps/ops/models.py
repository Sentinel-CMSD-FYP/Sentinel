"""What the site map keeps between restarts: configuration (FR9), accounts and audit (FR10),
and every alert, suggestion, outcome and event (FR8). Live cell values are not stored here;
they live in the engine's memory for the last hour (``apps.ops.engine``).

Field names follow the SRS wire shapes (apps/web/src/domain/types.ts); ``wire()`` on each
model returns exactly that shape.
"""

from __future__ import annotations

from datetime import UTC, datetime

from django.db import models

from . import constants as C


def iso(dt: datetime | None) -> str | None:
    """ISO 8601 in UTC with milliseconds, the format of every SRS timestamp."""
    if dt is None:
        return None
    dt = dt.astimezone(UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def iso_ms(ms: float) -> str:
    return iso(datetime.fromtimestamp(ms / 1000, UTC))


def from_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class Site(models.Model):
    site_id = models.CharField(primary_key=True, max_length=40)
    name = models.CharField(max_length=120)
    plan_image_url = models.TextField(blank=True, default="")
    extent_w_m = models.FloatField()
    extent_h_m = models.FloatField()
    created_at = models.DateTimeField()
    cell_size_m = models.FloatField(default=C.CELL_SIZE_M)
    origin_lat = models.FloatField()
    origin_lon = models.FloatField()
    cols = models.IntegerField(default=C.GRID_COLS)
    rows = models.IntegerField(default=C.GRID_ROWS)
    risk_scorer = models.CharField(max_length=8, default="rule")  # rule, g or f (decision 0039)

    def wire(self) -> dict:
        return {"id": self.site_id, "name": self.name, "planImageUrl": self.plan_image_url,
                "groundExtentM": {"width": self.extent_w_m, "height": self.extent_h_m},
                "createdAt": iso(self.created_at)}

    def grid(self) -> dict:
        return {"siteId": self.site_id, "cellSizeM": self.cell_size_m,
                "originLatLon": {"lat": self.origin_lat, "lon": self.origin_lon},
                "cols": self.cols, "rows": self.rows}


class CellAttr(models.Model):
    """Static attributes of one cell. Every cell of the grid has a row."""

    site = models.ForeignKey(Site, on_delete=models.CASCADE, related_name="cells")
    cell_id = models.CharField(max_length=12)
    col = models.IntegerField()
    row = models.IntegerField()
    walkable = models.BooleanField(default=True)
    is_exit = models.BooleanField(default=False)
    is_barrier = models.BooleanField(default=False)
    is_obstruction = models.BooleanField(default=False)

    class Meta:
        unique_together = [("site", "cell_id")]

    def wire(self, zone_id: str | None, centre: dict) -> dict:
        return {"cellId": self.cell_id, "gridId": f"grid_{self.site_id}", "col": self.col,
                "row": self.row, "centreLatLon": centre, "walkable": self.walkable,
                "isExit": self.is_exit, "isBarrier": self.is_barrier,
                "isObstruction": self.is_obstruction, "zoneId": zone_id}


class Zone(models.Model):
    site = models.ForeignKey(Site, on_delete=models.CASCADE, related_name="zones")
    zone_id = models.CharField(max_length=40)
    name = models.CharField(max_length=120)
    cell_ids = models.JSONField(default=list)
    risk_threshold = models.FloatField(default=C.DEFAULT_ALERT_THRESHOLD)
    density_threshold = models.FloatField(default=C.DEFAULT_DENSITY_THRESHOLD)

    class Meta:
        unique_together = [("site", "zone_id")]
        ordering = ["zone_id"]

    def wire(self) -> dict:
        return {"zoneId": self.zone_id, "siteId": self.site_id, "name": self.name,
                "cellIds": self.cell_ids, "riskThreshold": self.risk_threshold,
                "densityThreshold": self.density_threshold}


class Exit(models.Model):
    site = models.ForeignKey(Site, on_delete=models.CASCADE, related_name="exits")
    exit_id = models.CharField(max_length=40)
    cell_ids = models.JSONField(default=list)
    capacity_per_min = models.FloatField()
    label = models.CharField(max_length=120)

    class Meta:
        unique_together = [("site", "exit_id")]
        ordering = ["exit_id"]

    def wire(self) -> dict:
        return {"exitId": self.exit_id, "siteId": self.site_id, "cellIds": self.cell_ids,
                "capacityPerMin": self.capacity_per_min, "label": self.label}


class ThresholdSet(models.Model):
    """One row per version; the newest version of a zone is the one in force."""

    site = models.ForeignKey(Site, on_delete=models.CASCADE, related_name="thresholds")
    zone_id = models.CharField(max_length=40)
    risk_threshold = models.FloatField()
    density_threshold = models.FloatField()
    version = models.IntegerField()
    changed_by = models.CharField(max_length=80)
    changed_at = models.DateTimeField()

    class Meta:
        unique_together = [("site", "zone_id", "version")]

    def wire(self) -> dict:
        return {"siteId": self.site_id, "zoneId": self.zone_id,
                "riskThreshold": self.risk_threshold, "densityThreshold": self.density_threshold,
                "version": self.version, "changedBy": self.changed_by,
                "changedAt": iso(self.changed_at)}


class SetupProposal(models.Model):
    proposal_id = models.CharField(primary_key=True, max_length=40)
    site = models.ForeignKey(Site, on_delete=models.CASCADE, related_name="proposals")
    cell_ids = models.JSONField(default=list)
    proposed_attribute = models.CharField(max_length=20)
    confidence = models.FloatField()
    status = models.CharField(max_length=20, default="PENDING")
    source = models.CharField(max_length=120, blank=True, default="")

    def wire(self) -> dict:
        return {"proposalId": self.proposal_id, "siteId": self.site_id, "cellIds": self.cell_ids,
                "proposedAttribute": self.proposed_attribute, "confidence": self.confidence,
                "status": self.status}


class Account(models.Model):
    user_id = models.CharField(primary_key=True, max_length=80)
    username = models.CharField(max_length=80, unique=True)
    role = models.CharField(max_length=20)
    active = models.BooleanField(default=True)
    password = models.CharField(max_length=200)  # a Django password hash, never the password
    created_at = models.DateTimeField()
    last_login_at = models.DateTimeField(null=True)

    def wire(self) -> dict:
        return {"userId": self.user_id, "username": self.username, "role": self.role,
                "active": self.active, "createdAt": iso(self.created_at),
                "lastLoginAt": iso(self.last_login_at)}


class Drone(models.Model):
    """A drone of the fleet and the footage it replays (there is no live aircraft yet)."""

    drone_id = models.CharField(primary_key=True, max_length=20)
    site = models.ForeignKey(Site, on_delete=models.CASCADE, related_name="drones")
    label = models.CharField(max_length=80)
    assigned_zone_id = models.CharField(max_length=40, null=True, blank=True)
    source_clip = models.CharField(max_length=120, blank=True, default="")
    altitude_m = models.FloatField()
    hfov_deg = models.FloatField()
    anchor_col = models.IntegerField(null=True)  # south west footprint cell, set on assignment
    anchor_row = models.IntegerField(null=True)

    class Meta:
        ordering = ["drone_id"]


class Alert(models.Model):
    alert_id = models.CharField(primary_key=True, max_length=20)
    raised_at = models.DateTimeField(db_index=True)
    site = models.ForeignKey(Site, on_delete=models.CASCADE, related_name="alerts")
    zone_id = models.CharField(max_length=40)
    cell_id = models.CharField(max_length=12)
    score = models.FloatField()
    threshold = models.FloatField()
    band = models.CharField(max_length=12)
    status = models.CharField(max_length=14, default="OPEN")
    attribution = models.JSONField(default=list)
    acknowledged_by = models.CharField(max_length=80, null=True)
    acknowledged_at = models.DateTimeField(null=True)
    cleared_at = models.DateTimeField(null=True)
    risk_model = models.CharField(max_length=8, default="rule")  # the scorer that raised it

    def wire(self) -> dict:
        return {"alertId": self.alert_id, "raisedAt": iso(self.raised_at),
                "siteId": self.site_id, "zoneId": self.zone_id, "cellId": self.cell_id,
                "score": self.score, "threshold": self.threshold, "band": self.band,
                "status": self.status, "attribution": self.attribution,
                "acknowledgedBy": self.acknowledged_by,
                "acknowledgedAt": iso(self.acknowledged_at), "riskModel": self.risk_model}


class Suggestion(models.Model):
    suggestion_id = models.CharField(primary_key=True, max_length=20)
    alert = models.ForeignKey(Alert, on_delete=models.CASCADE, related_name="suggestions")
    rank = models.IntegerField()
    status = models.CharField(max_length=12)
    action = models.CharField(max_length=24)
    target_exit_id = models.CharField(max_length=40, null=True)
    route_cells = models.JSONField(default=list)
    text = models.TextField()
    text_source = models.CharField(max_length=10, default="TEMPLATE")
    rationale = models.TextField()
    safeguards = models.JSONField(default=list)
    confirmed_by = models.CharField(max_length=80, null=True)
    confirmed_at = models.DateTimeField(null=True)
    dismissed_by = models.CharField(max_length=80, null=True)
    dismissed_at = models.DateTimeField(null=True)

    class Meta:
        ordering = ["alert_id", "rank"]

    def wire(self) -> dict:
        return {"suggestionId": self.suggestion_id, "alertId": self.alert_id, "rank": self.rank,
                "status": self.status, "action": self.action,
                "targetExitId": self.target_exit_id, "routeCells": self.route_cells,
                "text": self.text, "textSource": self.text_source, "rationale": self.rationale,
                "safeguards": self.safeguards, "confirmedBy": self.confirmed_by,
                "confirmedAt": iso(self.confirmed_at), "dismissedBy": self.dismissed_by,
                "dismissedAt": iso(self.dismissed_at)}


class Outcome(models.Model):
    suggestion = models.OneToOneField(Suggestion, primary_key=True, on_delete=models.CASCADE,
                                      related_name="outcome")
    confirmed_at = models.DateTimeField()
    window_ends_at = models.DateTimeField()
    affected_cells = models.JSONField(default=list)
    risk_at_confirm = models.FloatField()
    # the highest risk read in the judged final part of the window, null until one is read
    peak_risk_in_window = models.FloatField(null=True)
    trajectory = models.JSONField(default=list)
    verdict = models.CharField(max_length=10, default="PENDING")

    def wire(self) -> dict:
        return {"suggestionId": self.suggestion_id, "confirmedAt": iso(self.confirmed_at),
                "windowEndsAt": iso(self.window_ends_at), "affectedCells": self.affected_cells,
                "riskAtConfirm": self.risk_at_confirm,
                "peakRiskInWindow": self.peak_risk_in_window, "trajectory": self.trajectory,
                "verdict": self.verdict}


class HistoryEvent(models.Model):
    event_id = models.CharField(primary_key=True, max_length=40)
    ts = models.DateTimeField(db_index=True)
    type = models.CharField(max_length=16)
    site_id = models.CharField(max_length=40)
    zone_id = models.CharField(max_length=40, null=True)
    summary = models.TextField()
    ref_id = models.CharField(max_length=40)

    class Meta:
        ordering = ["-ts"]

    def wire(self) -> dict:
        return {"eventId": self.event_id, "ts": iso(self.ts), "type": self.type,
                "siteId": self.site_id, "zoneId": self.zone_id, "summary": self.summary,
                "refId": self.ref_id}


class AuditEntry(models.Model):
    entry_id = models.CharField(primary_key=True, max_length=40)
    ts = models.DateTimeField(db_index=True)
    actor_id = models.CharField(max_length=80)
    action = models.CharField(max_length=40)
    target_type = models.CharField(max_length=40)
    target_id = models.CharField(max_length=80)
    previous_value = models.JSONField(null=True)
    new_value = models.JSONField(null=True)

    class Meta:
        ordering = ["-ts"]

    def wire(self) -> dict:
        return {"entryId": self.entry_id, "ts": iso(self.ts), "actorId": self.actor_id,
                "action": self.action, "targetType": self.target_type,
                "targetId": self.target_id, "previousValue": self.previous_value,
                "newValue": self.new_value}


class ZoneSample(models.Model):
    """One zone.update per tick, kept for history and analytics beyond the live hour."""

    site_id = models.CharField(max_length=40)
    zone_id = models.CharField(max_length=40)
    ts = models.DateTimeField(db_index=True)
    payload = models.JSONField()

    class Meta:
        indexes = [models.Index(fields=["site_id", "zone_id", "ts"])]


class Counter(models.Model):
    """Running numbers for readable ids (A-1001, SG-0001, ...)."""

    name = models.CharField(primary_key=True, max_length=20)
    value = models.IntegerField(default=0)
