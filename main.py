
from src.git_repo_agent.document_loader import lazy_load_directory


def main():
    print("Hello from git-repo-agent!")
    docs = list(lazy_load_directory("/Users/jello/PycharmProjects/ingestion-repo"))
    print(docs[0])


if __name__ == "__main__":
    main()
