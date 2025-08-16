# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# -*- coding: utf-8 -*-
"""
This script defines a Google Agent Engine agent capable of checking the CPU
utilization of Google Compute Engine (GCE) virtual machines.

The agent exposes a tool, `get_cpu_utilization`, which uses the Google Cloud
Monitoring API to fetch the average CPU usage for all VMs within a specified
project and zone over the last 5 minutes.

Prerequisites:
  - Python packages: `google-cloud-monitoring`, `google-cloud-compute`, `google-adk[vertexai]`
  - Enabled GCP APIs: 'compute.googleapis.com', 'monitoring.googleapis.com'
  - Required IAM Permissions: 'roles/compute.viewer', 'roles/monitoring.viewer'

Usage:
  - Configure the user_project_id and user_zone variables in the __main__ block.
  - Run the script: `python your_script_name.py`
"""

import asyncio
import datetime
import logging
import os

import google.auth
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.api_core.exceptions import GoogleAPICallError
from google.genai import types as genai_types
from google.cloud import monitoring_v3


# --- 1. Logging Configuration ---
# Set up basic logging to output informational messages. This is more robust
# than print() for applications, as it includes timestamps and log levels.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)


# --- 2. ADK Environment Setup ---
# Set default environment variables that might be required by the ADK when this
# module is imported.
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "us-central1")
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "True")


# --- 3. Agent Tool Definition ---
def get_cpu_utilization(project_id: str, zone: str) -> str:
    """
    Checks the average CPU utilization over the last 5 minutes for all VMs in a
    specified GCP project and zone.

    Args:
        project_id: The Google Cloud project ID.
        zone: The zone where the VMs are located (e.g., 'us-central1-a').

    Returns:
        A formatted string containing the VM name, instance ID, and its CPU
        utilization, or an error message if the operation fails.
    """
    logging.info(f"Executing tool: get_cpu_utilization for project='{project_id}', zone='{zone}'")
    try:
        # Initialize the client for the Cloud Monitoring API.
        client = monitoring_v3.MetricServiceClient()

        # Define the time window for the query. We'll look at the last 5 minutes.
        now = datetime.datetime.now(datetime.timezone.utc)
        start_time = now - datetime.timedelta(minutes=5)
        
        # The Monitoring API requires the time to be in a specific TimeInterval object format.
        interval = monitoring_v3.types.TimeInterval(
            {
                "end_time": {"seconds": int(now.timestamp())},
                "start_time": {"seconds": int(start_time.timestamp())},
            }
        )

        # Construct a filter to query the specific metric. This is the core of the request.
        # - metric.type: Specifies the metric to query (CPU utilization).
        # - resource.type: Narrows the search to "gce_instance" resources.
        # - resource.labels: Filters further by the specified project and zone.
        filter_str = (
            f'metric.type = "compute.googleapis.com/instance/cpu/utilization" AND '
            f'resource.type = "gce_instance" AND '
            f'resource.labels.project_id = "{project_id}" AND '
            f'resource.labels.zone = "{zone}"'
        )

        # Define an aggregation. Instead of getting a raw stream of data points,
        # we ask the API to calculate the average (mean) value for each VM over our 5-minute window.
        # This simplifies the result to a single data point per VM.
        aggregation = monitoring_v3.types.Aggregation(
            alignment_period={"seconds": 300},  # 5 minutes, matching our interval
            per_series_aligner=monitoring_v3.types.Aggregation.Aligner.ALIGN_MEAN,
            cross_series_reducer=monitoring_v3.types.Aggregation.Reducer.REDUCE_NONE,
        )

        logging.info("Sending request to Cloud Monitoring API...")
        # Build the request object to pass to the API. This is more robust
        # and compatible across different library versions.
        request = monitoring_v3.ListTimeSeriesRequest(
            name=f"projects/{project_id}",
            filter=filter_str,
            interval=interval,
            view=monitoring_v3.types.ListTimeSeriesRequest.TimeSeriesView.FULL,
            aggregation=aggregation,
        )
        results = client.list_time_series(request=request)

        # Process the time series data returned by the API.
        output_lines = []
        vm_count = 0
        for result in results:
            vm_count += 1
            # Extract the VM name and unique instance ID from the resource labels.
            instance_name = result.metric.labels.get("instance_name", "N/A")
            instance_id = result.resource.labels.get("instance_id", "N/A")

            # Because of our aggregation, there should be at most one data point.
            if result.points:
                # The raw value is a fraction (e.g., 0.0531). Multiply by 100 to get a percentage.
                cpu_utilization_value = result.points[0].value.double_value * 100
                output_lines.append(
                    f"  - VM Name: {instance_name}, Instance ID: {instance_id}, CPU Utilization: {cpu_utilization_value:.2f}%"
                )
            else:
                # This case might occur if a VM was just created/deleted or has no data.
                output_lines.append(
                    f"  - VM Name: {instance_name}, Instance ID: {instance_id}, CPU Utilization: No data available in time range"
                )
        
        if not vm_count:
            logging.info(f"No monitoring data found for VMs in project '{project_id}', zone '{zone}'.")
            return f"No VMs found or no monitoring data available in project '{project_id}' and zone '{zone}'."

        # Format the final user-friendly output string.
        header = f"CPU Utilization for {vm_count} VM(s) in project '{project_id}', zone '{zone}':\n"
        final_output = header + "\n".join(output_lines)
        logging.info(f"Successfully retrieved data for {vm_count} VMs.")
        return final_output

    except GoogleAPICallError as e:
        # Log the detailed technical error for debugging purposes.
        logging.error(f"A Google Cloud API error occurred: {e}", exc_info=True)
        # Provide a specific, actionable message for permission errors.
        if e.code == 403:
            return (
                "A 403 Permission Denied error occurred. This indicates the agent is not authorized. "
                "When this agent is deployed on Agent Engine, its underlying service account "
                "must be granted the 'Monitoring Viewer' and 'Compute Viewer' IAM roles on the "
                f"target project ('{project_id}')."
            )
        # Return a generic but helpful error for other API issues.
        return f"An API error occurred: {e}. Please check if the project ID ('{project_id}') and zone are correct."
    except Exception as e:
        # Catch any other unexpected errors.
        logging.error(f"An unexpected error occurred: {e}", exc_info=True)
        return (
            "An unexpected error occurred while executing the tool. Please check the logs for details."
        )


# --- 4. Agent Definition ---
# This is the main agent. It is configured with a model, instructions, and the
# list of tools it is allowed to use.
root_agent = Agent(
    name="root_agent",
    model="gemini-2.5-flash",
    instruction="You are a helpful Google Cloud assistant. When asked for CPU utilization, use the available tool.",
    tools=[get_cpu_utilization], # Register our function as a callable tool.
)


# --- 5. Main Execution Block ---
# This block runs when the script is executed directly.
async def main():
    """Sets up and runs the agent for a local test query."""
    # --- Google Cloud Project Setup for local execution ---
    user_project_id = None
    try:
        # Attempt to automatically determine the project ID from the environment.
        _, user_project_id = google.auth.default()
        os.environ.setdefault("GOOGLE_CLOUD_PROJECT", user_project_id)
        logging.info(f"Using default GCP project: {user_project_id}")
    except google.auth.exceptions.DefaultCredentialsError:
        logging.error("Authentication failed. Could not find default credentials.")
        logging.info(
            "Please run `gcloud auth application-default login` or set the"
            " project ID manually in this script."
        )

    # IMPORTANT: The script will try to use your default GCP project.
    # You can override the zone by changing the value below.
    user_zone = "us-central1-a"

    if not user_project_id:
        logging.warning(
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        )
        logging.warning(
            "!!! GCP Project ID not found. Please edit the script to set  !!!"
        )
        logging.warning(
            "!!! `user_project_id` manually, or authenticate with gcloud. !!!"
        )
        logging.warning(
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        )
        return  # Exit if no project ID

    # --- ADK Runner Setup ---
    # The ADK uses a Runner to manage the agent's execution and state.
    # For local testing, we use a simple in-memory session service.
    session_service = InMemorySessionService()
    session_id = "test-session"
    await session_service.create_session(
        app_name="cpu-utilization-agent", user_id="test-user", session_id=session_id
    )
    runner = Runner(
        agent=root_agent,
        app_name="cpu-utilization-agent",
        session_service=session_service,
    )

    # The agent will parse this natural language query, identify the intent,
    # extract the parameters (project_id, zone), and call the correct tool.
    query = f"What is the CPU utilization for all VMs in project {user_project_id} and zone {user_zone}?"
    logging.info(f"Sending query to agent: \"{query}\"")

    # The runner executes the agent asynchronously and yields events.
    # We listen for the final response event to get the agent's answer.
    print("\n--- Agent Response ---")
    async for event in runner.run_async(
        user_id="test-user",
        session_id=session_id,
        new_message=genai_types.Content(
            role="user", parts=[genai_types.Part.from_text(text=query)]
        ),
    ):
        if event.is_final_response() and event.content and event.content.parts:
            print(event.content.parts[0].text)
    print("----------------------")


if __name__ == "__main__":
    asyncio.run(main())