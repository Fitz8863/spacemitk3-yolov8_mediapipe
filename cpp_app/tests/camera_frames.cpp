#include "../../src/native/camera_bridge.cpp"
#include <gst/app/gstappsrc.h>
#include <iostream>

namespace {
void open_fixture(Capture& capture) {
    capture.width=4;capture.height=4;
    GError* error=nullptr;
    capture.pipeline=gst_parse_launch("appsrc name=source format=time ! appsink name=frames sync=false max-buffers=8 drop=false enable-last-sample=false wait-on-eos=false",&error);
    if(error || !capture.pipeline)throw std::runtime_error("Cannot open test pipeline");
    capture.sink=GST_APP_SINK(gst_bin_get_by_name(GST_BIN(capture.pipeline),"frames"));
    GstElement* source=gst_bin_get_by_name(GST_BIN(capture.pipeline),"source");
    GstCaps* caps=gst_caps_from_string("video/x-raw,format=NV12,width=4,height=4,framerate=30/1");
    gst_app_src_set_caps(GST_APP_SRC(source),caps);gst_caps_unref(caps);gst_object_unref(source);
    gst_element_set_state(capture.pipeline,GST_STATE_PLAYING);
}
void push(Capture& capture,GstBufferFlags flags,uint8_t value,int pts_ms) {
    GstElement* source=gst_bin_get_by_name(GST_BIN(capture.pipeline),"source");
    GstBuffer* buffer=gst_buffer_new_allocate(nullptr,24,nullptr);
    gst_buffer_memset(buffer,0,value,24);GST_BUFFER_PTS(buffer)=pts_ms*GST_MSECOND;
    if(flags)GST_BUFFER_FLAG_SET(buffer,flags);
    auto status=gst_app_src_push_buffer(GST_APP_SRC(source),buffer);gst_object_unref(source);
    if(status!=GST_FLOW_OK)throw std::runtime_error("Cannot push test frame");
}
}
int main() {
    try {
        gst_init(nullptr,nullptr);
        {
            Capture capture;open_fixture(capture);
            push(capture,GST_BUFFER_FLAG_CORRUPTED,1,1);
            push(capture,GST_BUFFER_FLAG_DECODE_ONLY,2,2);
            push(capture,GST_BUFFER_FLAG_GAP,3,3);
            push(capture,static_cast<GstBufferFlags>(0),77,99);
            std::array<uint8_t,24> output{};double pts=-1;
            if(capture.pull(output.data(),&pts,1000)!=1 || pts!=99. ||
               !std::all_of(output.begin(),output.end(),[](auto x){return x==77;}))
                throw std::runtime_error("Invalid decoder frame reached the model consumer");
        }
        {
            Capture capture;open_fixture(capture);
            push(capture,GST_BUFFER_FLAG_CORRUPTED,7,1);
            std::array<uint8_t,24> output{};output.fill(202);double pts=-1;
            const auto before=std::chrono::steady_clock::now();
            const auto result=capture.pull(output.data(),&pts,50);
            const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-before).count();
            if(result!=0 || ms<20 || ms>500 || !std::all_of(output.begin(),output.end(),[](auto x){return x==202;}))
                throw std::runtime_error("Dropping invalid frames changed timeout or destination buffer");
        }
        std::cout<<"PASS: corrupted/decode-only/gap frames rejected; read timeout preserved\n";
        return 0;
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
