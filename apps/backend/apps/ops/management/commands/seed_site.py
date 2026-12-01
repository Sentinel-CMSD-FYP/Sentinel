from django.core.management.base import BaseCommand

from apps.ops import seed


class Command(BaseCommand):
    help = "Create the demo site of the site map (apps/web): grid, zones, exits, accounts, drones."

    def add_arguments(self, parser):
        parser.add_argument("--reset", action="store_true",
                            help="delete the site and every account first")

    def handle(self, *args, reset=False, **options):
        site = seed.seed(reset=reset)
        self.stdout.write(f"site {site.site_id}: {site.zones.count()} zones, "
                          f"{site.exits.count()} exits, {site.drones.count()} drones")
