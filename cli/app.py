import requests
import sys
from rich.console import Console
from rich.table import Table

API_URL = "http://localhost:8081"
console = Console()


def get_recommendations(user_id, n=5, genre=None):
    """Appel API pour récupérer les recommandations"""
    params = {"n": n}
    if genre:
        params["genre"] = genre

    try:
        response = requests.get(f"{API_URL}/recommend/{user_id}", params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        console.print(f"[bold red]❌ Erreur API:[/bold red] {e}")
        return None


def display_recommendations(data):
    """Affichage des recommandations avec rich Table"""
    if not data or "recommendations" not in data:
        console.print("[yellow]Aucune recommandation disponible.[/yellow]")
        return

    console.print(f"\n🎬 Recommandations pour l'utilisateur {data['user_id']}:\n")

    table = Table(title="Top Recommendations")
    table.add_column("No", style="cyan")
    table.add_column("Titre", style="magenta")
    table.add_column("Genres", style="green")

    for i, movie in enumerate(data["recommendations"], 1):
        genres = movie["genres"].replace("|", " | ")
        table.add_row(str(i), movie["title"], genres)

    console.print(table)


def main():
    console.print("[bold blue]CLI Movie Recommender[/bold blue]\n")
    try:
        user_id = int(input("Enter user id: "))
    except ValueError:
        console.print("[red]❌ User ID must be an integer[/red]")
        return

    genre_filter = input("Filtrer par genre (optionnel) : ").strip() or None
    n = input("Nombre de recommandations [default=5] : ").strip()
    n = int(n) if n.isdigit() else 5

    data = get_recommendations(user_id, n=n, genre=genre_filter)
    display_recommendations(data)


if __name__ == "__main__":
    main()
