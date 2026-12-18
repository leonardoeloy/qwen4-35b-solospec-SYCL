#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#include <pthread.h>
#include <thread>
#include <atomic>
// One-shot diagnostic in an isolated benchmark worker only.
static std::atomic<bool> q4_prompt_returned{false};
static void q4_prompt_stack(int){
    void *frames[48];
    int n=backtrace(frames,48);
    backtrace_symbols_fd(frames,n,2);
}
static void q4_prompt_watch(){
    auto owner=pthread_self();
    struct sigaction sa{};
    sa.sa_handler=q4_prompt_stack;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGUSR2,&sa,nullptr);
    std::thread([owner]{
        sleep(8);
        if(!q4_prompt_returned.load()){
            pthread_kill(owner,SIGUSR2);
            sleep(6);
            if(!q4_prompt_returned.load())_exit(88);
        }
    }).detach();
}
