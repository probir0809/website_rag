import logfire

# Tests must never export to the real Logfire project.
logfire.configure(send_to_logfire=False, console=False)
