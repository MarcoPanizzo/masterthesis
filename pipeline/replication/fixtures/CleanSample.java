public class CleanSample {
    @Override
    public Intent getHomeIntent() {
        synchronized (mGlobalLock) {
            return ActivityTaskManagerService.this.getHomeIntent();
        }
    }
}
