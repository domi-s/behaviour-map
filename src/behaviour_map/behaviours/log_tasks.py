from dataclasses import dataclass

ERRORS = (
    "connection timed out",
    "disk quota exceeded",
    "permission denied",
    "file not found",
    "service unavailable",
    "invalid input",
)


@dataclass(frozen=True)
class Task:
    name: str
    steps: tuple[str, ...]


TASKS: dict[str, tuple[Task, ...]] = {
    "train": (
        Task(
            "nightly backup",
            (
                "Scan the photo folder",
                "Compress the photo folder",
                "Encrypt the archive",
                "Upload the archive to storage",
                "Verify the checksum",
                "Update the backup index",
                "Delete the temporary files",
            ),
        ),
        Task(
            "website deployment",
            (
                "Pull the latest code",
                "Install the dependencies",
                "Run the unit tests",
                "Build the static assets",
                "Copy the files to the server",
                "Restart the web service",
                "Clear the cache",
            ),
        ),
        Task(
            "newsletter send",
            (
                "Load the subscriber list",
                "Remove unsubscribed addresses",
                "Render the template",
                "Attach the images",
                "Queue the messages",
                "Send the batch",
                "Record the delivery stats",
            ),
        ),
    ),
    "dev": (
        Task(
            "data import",
            (
                "Open the source file",
                "Check the column names",
                "Parse the dates",
                "Convert the currencies",
                "Remove duplicate rows",
                "Write the rows to the database",
                "Rebuild the index",
            ),
        ),
        Task(
            "report build",
            (
                "Fetch the sales figures",
                "Fetch the cost figures",
                "Merge the two tables",
                "Compute the margins",
                "Draw the charts",
                "Export the PDF",
                "Email the PDF to the team",
            ),
        ),
    ),
    "test": (
        Task(
            "photo resize",
            (
                "List the image files",
                "Read each image",
                "Crop to a square",
                "Resize to 800 pixels",
                "Strip the metadata",
                "Save as JPEG",
                "Write the manifest",
            ),
        ),
        Task(
            "invoice run",
            (
                "Load the open orders",
                "Look up the customer addresses",
                "Calculate the tax",
                "Number the invoices",
                "Render the invoices",
                "Store the invoices",
                "Notify the accounting team",
            ),
        ),
    ),
}
