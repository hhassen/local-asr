import boto3

# Settings
BATCH_CLIENT = boto3.client('batch', region_name='us-east-1')
QUEUE_NAME = 'asr-bench-queue'

def terminate_all_in_queue():
    # We check all states where a job might be "stuck" or "running"
    states = ['SUBMITTED', 'PENDING', 'RUNNABLE', 'STARTING', 'RUNNING']
    
    for state in states:
        print(f"Checking for jobs in state: {state}...")
        jobs = BATCH_CLIENT.list_jobs(jobQueue=QUEUE_NAME, jobStatus=state)
        
        for job in jobs.get('jobSummaryList', []):
            job_id = job['jobId']
            print(f"Terminating {job_id}...")
            BATCH_CLIENT.terminate_job(
                jobId=job_id,
                reason='User-initiated mass termination'
            )

if __name__ == "__main__":
    terminate_all_in_queue()